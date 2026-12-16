"""Optional GUNW coherence input, grid alignment, and water evidence.

All HDF5 reads use the same local/S3 reader as GCOV. Raster operations are
windowed; neither a full GUNW nor the full GCOV mosaic is held in memory.
"""

import copy
import csv
import json
import logging
import os
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from scipy.ndimage import convolve, distance_transform_edt, uniform_filter
from skimage.restoration import denoise_tv_bregman

from dswx_sar.common.read_h5_s3 import open_h5
from dswx_sar.nisar.backscatter_coherence_contrast import (
    iv_enabled,
    requested,
)


logger = logging.getLogger('dswx_sar')


IDENTIFICATION = '/science/LSAR/identification'
GRIDS = '/science/LSAR/GUNW/grids'
RAW_SUPPORT_METHODS = ('raw_support', 'raw_support_pooled')


def _text(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def _time(value):
    # datetime supports NISAR nanosecond strings (truncated to microseconds).
    return datetime.fromisoformat(_text(value).replace('Z', '+00:00')).replace(
        tzinfo=None
    )


def _identity(src, product):
    ident = src[IDENTIFICATION]
    result = {
        key: _text(ident[key][()])
        for key in ('trackNumber', 'frameNumber', 'orbitPassDirection')
    }
    result['trackNumber'] = int(result['trackNumber'])
    result['frameNumber'] = int(result['frameNumber'])
    result['orbitPassDirection'] = result['orbitPassDirection'].upper()
    prefixes = ('',) if product == 'GCOV' else ('reference', 'secondary')
    result['intervals'] = []
    for prefix in prefixes:
        start = (
            prefix + 'ZeroDopplerStartTime'
            if prefix
            else 'zeroDopplerStartTime'
        )
        end = prefix + 'ZeroDopplerEndTime' if prefix else 'zeroDopplerEndTime'
        result['intervals'].append(
            (_time(ident[start][()]), _time(ident[end][()]))
        )
    return result


def _matches(gcov, gunw):
    same_frame = all(
        gcov[key] == gunw[key]
        for key in ('trackNumber', 'frameNumber', 'orbitPassDirection')
    )
    start, end = gcov['intervals'][0]
    return same_frame and any(
        start <= other_end and other_start <= end
        for other_start, other_end in gunw['intervals']
    )


def split_inputs(paths):
    """Classify by HDF5 productType and reject every unmatched GUNW.

    GCOV coverage may be partial: each supplied GUNW must match at least one
    GCOV, but GCOV frames without a GUNW keep the original algorithm.
    """
    products = {'GCOV': [], 'GUNW': []}
    identities = {}
    for path in sorted(set(paths)):
        with open_h5(path) as src:
            # Classify by the data group so that GCOV files without
            # identification/productType (older or simulated products)
            # still follow the GCOV-only workflow.
            if '/science/LSAR/GUNW' in src:
                product = 'GUNW'
            elif '/science/LSAR/GCOV' in src:
                product = 'GCOV'
            else:
                raise ValueError(
                    f'Unsupported input (no GCOV/GUNW group): {path}'
                )
            products[product].append(path)
            # Preserve the GCOV-only path: extra InSAR matching metadata is
            # required only when GUNW is actually supplied.
    if not products['GCOV']:
        raise ValueError('At least one GCOV input is required.')
    if products['GUNW']:
        for product, files in products.items():
            for path in files:
                with open_h5(path) as src:
                    try:
                        identities[path] = _identity(src, product)
                    except (KeyError, ValueError) as error:
                        raise ValueError(
                            f'Invalid {product} matching metadata: {path}: '
                            f'{error}'

                        ) from error
    matches = {}
    for path in products['GUNW']:
        matches[path] = [
            gcov
            for gcov in products['GCOV']
            if _matches(identities[gcov], identities[path])
        ]
        if not matches[path]:
            raise ValueError(
                f'GUNW has no matching GCOV track/frame/direction and '
                f'reference or secondary acquisition: {path}'
            )
    return products['GCOV'], products['GUNW'], matches


def enabled(cfg, stage):
    options = getattr(cfg.groups.processing, 'gunw_coherence', None)
    return bool(
        options
        and getattr(options, stage).enabled
        and getattr(cfg.groups.input_file_group, 'gunw_file_path', [])
    )


def resolve_copol(cfg, selection='auto', available=None):
    """Resolve auto deterministically.

    An explicitly selected polarization is never silently replaced.
    """
    if available is None:
        available = cfg.groups.processing.polarizations
    available = set(available) & {'HH', 'VV'}
    if selection == 'auto':
        selection = next(
            (pol for pol in ('HH', 'VV') if pol in available), None
        )
    if selection not in available:
        raise ValueError(
            f'No selected co-polarization {selection!r}; '
            f'available={sorted(available)}'

        )
    return selection


def raster_path(cfg, polarization=None):
    suffix = f'_{polarization}' if polarization else ''
    return os.path.join(
        cfg.groups.product_path_group.scratch_path,
        f'mosaic_gunw_coherence{suffix}.tif',
    )


def raw_raster_path(cfg, polarization=None):
    suffix = f'_{polarization}' if polarization else ''
    return os.path.join(
        cfg.groups.product_path_group.scratch_path,
        f'mosaic_gunw_coherence_raw{suffix}.tif',
    )


def landcover_mask_options(options):
    """Validate the optional raw-coherence neighborhood rejection method."""

    result = {
        'method': getattr(options, 'method', 'threshold'),
        'worldcover_thresholds': [
            vars(item)
            for item in getattr(options, 'worldcover_thresholds', [])
        ],
    }
    worldcover_threshold_map(np.empty((0, 0)), options)

    if result['method'] not in (
        'threshold',
        'db_weight',
        *RAW_SUPPORT_METHODS,
    ):
        raise ValueError(
            'landcover_mask.method must be threshold, raw_support, or '
            'raw_support_pooled.'

        )

    if not np.isfinite(options.threshold) or not 0 <= options.threshold <= 1:
        raise ValueError('landcover_mask.threshold must be within [0,1].')

    if result['method'] in RAW_SUPPORT_METHODS:
        result.update(
            window_size=getattr(options, 'window_size', 3),
            support_fraction=getattr(options, 'support_fraction', 0.7),
            min_valid_fraction=getattr(options, 'min_valid_fraction', 0.5),
            save_diagnostics=getattr(options, 'save_diagnostics', True),
        )
        size = result['window_size']

        if (
            isinstance(size, bool)
            or not isinstance(size, (int, np.integer))
            or size < 3
            or size % 2 != 1
        ):
            raise ValueError(
                'landcover_mask.window_size must be an odd integer >= 3.'
            )
        for key in ('support_fraction', 'min_valid_fraction'):
            if not np.isfinite(result[key]) or not 0 < result[key] <= 1:
                raise ValueError(f'landcover_mask.{key} must be within (0,1].')

    if result['method'] == 'db_weight':
        db_weight = getattr(options, 'db_weight', None)
        result.update(
            backscatter_polarization=getattr(
                db_weight, 'backscatter_polarization', 'auto'
            ),
            backscatter_anchors=list(
                getattr(db_weight, 'backscatter_anchors', (-20.0, -8.0))
            ),
            coherence_thresholds=list(
                getattr(db_weight, 'coherence_thresholds', (0.4, 0.7))
            ),
            transition_width=getattr(db_weight, 'transition_width', 0.1),
            membership_threshold=getattr(
                db_weight, 'membership_threshold', 0.8
            ),
        )

        anchors = result['backscatter_anchors']
        thresholds = result['coherence_thresholds']

        if (
            len(anchors) != 2
            or not np.isfinite(anchors).all()
            or anchors[0] >= anchors[1]
        ):
            raise ValueError(
                'db_weight.backscatter_anchors must be two increasing dB '
                'values.'

            )

        if (
            len(thresholds) != 2
            or not 0 <= thresholds[0] <= thresholds[1] <= 1
        ):
            raise ValueError(
                'db_weight.coherence_thresholds must be ordered within [0, 1].'
            )
        width = result['transition_width']

        if not np.isfinite(width) or width <= 0:
            raise ValueError(
                'db_weight.transition_width must be finite and positive.'
            )

        if not 0 < result['membership_threshold'] <= 1:
            raise ValueError(
                'db_weight.membership_threshold must be within (0, 1].'
            )

        if result['backscatter_polarization'] not in ('auto', 'HH', 'VV'):
            raise ValueError(
                'db_weight.backscatter_polarization must be auto, HH or VV.'
            )

    return result


def clip7_requested(cfg):
    options = getattr(cfg.groups.processing, 'clip7_iv', None)
    coherence = cfg.groups.processing.gunw_coherence
    return bool(
        options
        and options.enabled
        and cfg.groups.input_file_group.gunw_file_path
        and 'HH' in cfg.groups.processing.polarizations
        and coherence.frequency == 'A'
        and coherence.polarization in ('auto', 'HH')
    )


def _needs_raw_support(cfg):

    if requested(cfg) or clip7_requested(cfg):
        return True
    return (
        enabled(cfg, 'landcover_mask')
        and landcover_mask_options(
            cfg.groups.processing.gunw_coherence.landcover_mask
        )['method']
        in RAW_SUPPORT_METHODS
    )


def _status_path(cfg):
    return os.path.join(
        cfg.groups.product_path_group.scratch_path, 'gunw_coherence_usage.json'
    )


def _mosaic_options(cfg):
    options = cfg.groups.processing.gunw_coherence
    result = {
        key: getattr(options, key)
        for key in (
            'source',
            'frequency',
            'polarization',
            'resampling',
            'mosaic_mode',
        )
    }
    result['filter'] = coherence_filter_options(options)
    result['raw_support'] = _needs_raw_support(cfg)
    if requested(cfg):
        iv_cfg = cfg.groups.processing.inundated_vegetation
        result['bcc_polarization'] = (
            iv_cfg.backscatter_coherence_contrast.polarization
        )
    return result


def coherence_filter_options(options):
    """Normalize only settings relevant to the selected coherence filter."""
    config = getattr(options, 'filter', None)
    if config is None or not getattr(config, 'enabled', False):
        return {'enabled': False}
    result = {
        'enabled': True,
        'method': getattr(config, 'method', 'bregman'),
        'block_size': getattr(config, 'block_size', 1024),
        'block_pad': getattr(config, 'block_pad', 32),
    }
    if result['method'] not in (
        'bregman',
        'magnitude_mean',
        'complex_mean',
        'adaptive_guided',
    ):
        raise ValueError(
            'Unknown gunw_coherence.filter.method: ' + result['method']
        )
    if result['method'] == 'adaptive_guided':
        guided = getattr(config, 'adaptive_guided', None)
        result.update(
            guide_polarization=getattr(guided, 'guide_polarization', 'auto'),
            guide_units=getattr(guided, 'guide_units', 'linear'),
            small_size=getattr(guided, 'small_size', 3),
            large_size=getattr(guided, 'large_size', 9),
            eps=getattr(guided, 'eps', 0.03**2),
            edge_scale=getattr(guided, 'edge_scale', 0.05),
            min_valid_fraction=getattr(guided, 'min_valid_fraction', 0.5),
            guide_limits=list(getattr(guided, 'guide_limits', (-30, -5))),
        )
        _validate_guided_parameters(
            result['small_size'],
            result['large_size'],
            result['eps'],
            result['edge_scale'],
            result['min_valid_fraction'],
            result['guide_limits'],
        )
        for key in ('block_size', 'block_pad'):
            value = result[key]
            minimum = 1 if key == 'block_size' else 0
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < minimum
            ):
                raise ValueError(f'{key} must be an integer >= {minimum}.')
        if result['guide_units'] not in ('linear', 'db'):
            raise ValueError('guide_units must be linear or db.')
        if result['guide_polarization'] not in ('auto', 'HH', 'VV'):
            raise ValueError('guide_polarization must be auto, HH or VV.')
        return result

    if result['method'] == 'bregman':
        bregman = getattr(config, 'bregman', None)
        result.update(
            lambda_value=getattr(bregman, 'lambda_value', 10.0),
            max_num_iter=getattr(bregman, 'max_num_iter', 250),
            eps=getattr(bregman, 'eps', 1e-4),
        )
    else:
        result.update(
            window_size=getattr(config, 'window_size', 3),
            min_valid_fraction=getattr(config, 'min_valid_fraction', 0.5),
        )
        window = result['window_size']
        if (
            isinstance(window, bool)
            or not isinstance(window, (int, np.integer))
            or window < 3
            or window % 2 != 1
        ):
            raise ValueError(
                'Coherence mean filter window_size must be an odd integer >= '
                '3.'

            )
        fraction = result['min_valid_fraction']
        if not np.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError(
                'Coherence min_valid_fraction must be within (0,1].'
            )
    for key in (
        ('lambda_value', 'eps') if result['method'] == 'bregman' else ()
    ):
        if not np.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(
                f'gunw_coherence.filter.{key} must be finite and > 0.'
            )
    keys = (
        ('block_size', 'block_pad', 'max_num_iter')
        if result['method'] == 'bregman'
        else ('block_size', 'block_pad')
    )
    for key in keys:
        value = result[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(
                f'gunw_coherence.filter.{key} must be a positive integer.'
            )
    if (
        result['method'] != 'bregman'
        and result['block_pad'] < result['window_size'] // 2
    ):
        raise ValueError(
            'Coherence block_pad must cover at least window_size // 2 pixels.'
        )
    return result


def mean_coherence(
    values,
    window_size=3,
    min_valid_fraction=0.5,
    interferogram=None,
    return_applied=False,
):
    """Masked scalar mean, or magnitude of mean(gamma * exp(i*phase)).

    Complex averaging is a phase-sensitive score, not an unbiased coherence
    re-estimate. Invalid center phase or insufficient support retains raw
    coherence; the original coherence valid footprint is always preserved.
    """
    if (
        isinstance(window_size, bool)
        or not isinstance(window_size, (int, np.integer))
        or window_size < 3
        or window_size % 2 != 1
    ):
        raise ValueError('window_size must be an odd integer >= 3.')
    if not np.isfinite(min_valid_fraction) or not 0 < min_valid_fraction <= 1:
        raise ValueError('min_valid_fraction must be within (0,1].')
    original = np.array(values, dtype=np.float32, copy=True)
    if original.ndim != 2:
        raise ValueError(
            'Coherence filtering requires a two-dimensional array.'
        )
    valid = np.isfinite(original) & (original >= 0) & (original <= 1)
    original[~valid] = np.nan
    samples = valid.copy()
    if interferogram is not None:
        if (
            not np.iscomplexobj(interferogram)
            or interferogram.shape != original.shape
        ):
            raise ValueError(
                'Interferogram must be complex and on the coherence grid.'
            )
        samples &= np.isfinite(interferogram) & (np.abs(interferogram) > 0)
    denominator = uniform_filter(
        samples.astype(np.float64), size=window_size, mode='constant', cval=0
    )
    apply = samples & (denominator + 1e-12 >= min_valid_fraction)
    if interferogram is None:
        total = uniform_filter(
            np.where(samples, original, 0).astype(np.float64),
            size=window_size,
            mode='constant',
            cval=0,
        )
    else:
        z = np.zeros(original.shape, dtype=np.complex128)
        z[samples] = original[samples] * np.exp(
            1j * np.angle(interferogram[samples])
        )
        real = uniform_filter(
            z.real, size=window_size, mode='constant', cval=0
        )
        imag = uniform_filter(
            z.imag, size=window_size, mode='constant', cval=0
        )
        total = np.hypot(real, imag)
    result = original.copy()
    result[apply] = np.clip(total[apply] / denominator[apply], 0, 1)
    return (result, apply) if return_applied else result


def filter_coherence(values, lambda_value=10.0, max_num_iter=250, eps=1e-4):
    """Bregman TV directly on [0,1] coherence; smaller lambda smooths more.

    Unlike the intensity filter, zero is valid and no logarithm is taken.
    Missing samples are temporarily nearest-valid extended, then restored.
    This is an extension approximation, not a masked TV objective.
    """
    for name, value in (('lambda_value', lambda_value), ('eps', eps)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and > 0.')
    if (
        isinstance(max_num_iter, bool)
        or not isinstance(max_num_iter, (int, np.integer))
        or max_num_iter < 1
    ):
        raise ValueError('max_num_iter must be a positive integer.')
    original = np.array(values, dtype=np.float32, copy=True)
    if original.ndim != 2:
        raise ValueError(
            'Coherence filtering requires a two-dimensional array.'
        )
    valid = np.isfinite(original) & (original >= 0) & (original <= 1)
    original[~valid] = np.nan
    if not valid.any():
        return original
    if valid.all():
        extended = original.copy()
    else:
        nearest = distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        extended = original[tuple(nearest)]
    # Protect the numerical solver against tiny edge tiles/native rasters.
    height, width = original.shape
    if min(height, width) < 3:
        extended = np.pad(
            extended,
            ((0, max(0, 3 - height)), (0, max(0, 3 - width))),
            mode='edge',
        )
    filtered = denoise_tv_bregman(
        extended,
        weight=float(lambda_value),
        max_num_iter=max_num_iter,
        eps=eps,
        isotropic=True,
        channel_axis=None,
    )[:height, :width]
    if not np.isfinite(filtered[valid]).all():
        raise RuntimeError(
            'Bregman coherence filtering produced nonfinite valid samples.'
        )
    filtered = np.clip(filtered, 0, 1).astype(np.float32)
    filtered[~valid] = np.nan
    return filtered


def _read_coherence_window(data, r0, r1, c0, c1):
    values = np.array(data[r0:r1, c0:c1], dtype=np.float32, copy=True)
    valid = np.isfinite(values) & (values >= 0) & (values <= 1)
    if '_FillValue' in data.attrs:
        valid &= values != np.asarray(
            data.attrs['_FillValue'], dtype=values.dtype
        )
    values[~valid] = np.nan
    return values


def _write_filtered_coherence(data, dst, settings, interferogram=None):
    """Filter overlapping 2-D tiles and write only their unpadded interiors."""
    size, pad = settings['block_size'], settings['block_pad']
    height, width = data.shape
    applied = False
    for row in range(0, height, size):
        bottom = min(row + size, height)
        r0, r1 = max(0, row - pad), min(height, bottom + pad)
        for col in range(0, width, size):
            right = min(col + size, width)
            c0, c1 = max(0, col - pad), min(width, right + pad)
            values = _read_coherence_window(data, r0, r1, c0, c1)
            interior = (
                slice(row - r0, bottom - r0),
                slice(col - c0, right - c0),
            )
            if np.isfinite(values[interior]).any():
                if settings['method'] == 'bregman':
                    filtered = filter_coherence(
                        values,
                        settings['lambda_value'],
                        settings['max_num_iter'],
                        settings['eps'],
                    )
                    applied = True
                else:
                    phase = None
                    if settings['method'] == 'complex_mean':
                        phase = np.array(
                            interferogram[r0:r1, c0:c1], copy=True
                        )
                        if '_FillValue' in interferogram.attrs:
                            fill = np.asarray(
                                interferogram.attrs['_FillValue'],
                                dtype=phase.dtype,
                            )
                            phase[phase == fill] = complex(np.nan, np.nan)
                    filtered, evaluated = mean_coherence(
                        values,
                        settings['window_size'],
                        settings['min_valid_fraction'],
                        phase,
                        return_applied=True,
                    )
                    applied |= bool(evaluated[interior].any())
                output = filtered[interior]
            else:
                output = values[interior]
            dst.write(
                output, 1, window=Window(col, row, right - col, bottom - row)
            )
    return applied


def record_usage(cfg, stage, used):
    with open(_status_path(cfg)) as stream:
        status = json.load(stream)
    pol_key = '_'.join(cfg.groups.processing.polarizations)
    status.setdefault(stage, {})[pol_key] = bool(used)
    with open(_status_path(cfg), 'w') as stream:
        json.dump(status, stream, indent=2)


def _dataset_grid(group, pol_group):
    # Product revisions have coordinates either alongside pol datasets or
    # at the parent interferogram grid. Never infer a nominal 20/80 m grid.
    def get(key):
        return pol_group[key] if key in pol_group else group[key]

    x, y = get('xCoordinates'), get('yCoordinates')
    dx, dy = float(get('xCoordinateSpacing')[()]), float(
        get('yCoordinateSpacing')[()]
    )
    if dx <= 0 or dy >= 0:
        raise ValueError('GUNW coherence requires a north-up, west-left grid.')
    transform = Affine(
        dx, 0, float(x[0]) - dx / 2, 0, dy, float(y[0]) - dy / 2
    )
    return (
        transform,
        rasterio.crs.CRS.from_epsg(int(get('projection')[()])),
        (len(y), len(x)),
    )


def extract_coherence(
    path,
    output,
    options,
    gcov_paths,
    lines_per_block,
    require_native_20m=False,
    processing_pols=None,
):
    """Export a native coherence grid with explicit NaN nodata."""
    gcov_pols = set()
    for gcov in gcov_paths:
        with open_h5(gcov) as src:
            key = (
                f'/science/LSAR/GCOV/grids/frequency{options.frequency}'
                '/listOfPolarizations'
            )
            if key in src:
                gcov_pols.update(_text(pol)[:2] for pol in src[key][()])
    with open_h5(path) as src:
        group_path = f'{GRIDS}/frequency{options.frequency}/{options.source}'
        if group_path not in src:
            raise ValueError(
                f'Missing selected coherence grid {group_path}: {path}'
            )
        group = src[group_path]
        available = sorted(
            pol for pol in gcov_pols if f'{pol}/coherenceMagnitude' in group
        )
        if processing_pols is not None:
            available = [pol for pol in available if pol in processing_pols]
        if options.polarization == 'auto':
            available = [p for p in available if p in ('HH', 'VV')]
            pol = available[0] if available else None
        else:
            pol = (
                options.polarization
                if options.polarization in available
                else None
            )
        if pol is None:
            raise ValueError(
                'No selected GUNW coherence polarization shared with GCOV: '
                f'{path}'

            )
        pol_group = group[pol]
        data = pol_group['coherenceMagnitude']
        transform, crs, shape = _dataset_grid(group, pol_group)
        if data.shape != shape:
            raise ValueError(
                f'GUNW coherence coordinates/shape disagree: {path}'
            )
        filtering = coherence_filter_options(options)
        if filtering.get('method') == 'adaptive_guided':
            raise ValueError(
                'adaptive_guided must run through mosaic(), after grid '
                'alignment.'

            )
        interferogram = None
        if filtering['enabled'] or require_native_20m:
            if not (
                np.isclose(transform.a, 20, rtol=0, atol=0.1)
                and np.isclose(-transform.e, 20, rtol=0, atol=0.1)
            ):
                raise ValueError(
                    'GUNW coherence filtering/raw support requires a native '
                    '20 m coherence grid; '

                    'select source: wrappedInterferogram for native 20 m '
                    'processing. '

                    f'Found spacing ({transform.a}, {transform.e}): {path}'
                )
        if filtering['enabled']:
            if filtering['method'] == 'complex_mean':
                if (
                    options.source != 'wrappedInterferogram'
                    or 'wrappedInterferogram' not in pol_group
                ):
                    raise ValueError(
                        'complex_mean requires the wrappedInterferogram '
                        'dataset on the native coherence grid: '

                        + path
                    )
                interferogram = pol_group['wrappedInterferogram']
                if (
                    interferogram.shape != shape
                    or interferogram.dtype.kind != 'c'
                ):
                    raise ValueError(
                        'complex_mean requires a complex interferogram with '
                        'the same shape as coherence: '

                        + path
                    )
            logger.info(
                'Filtering native 20 m GUNW coherence with %s: %s: %s',
                filtering['method'],
                filtering,
                path,
            )
        profile = dict(
            driver='GTiff',
            height=shape[0],
            width=shape[1],
            count=1,
            dtype='float32',
            crs=crs,
            transform=transform,
            nodata=np.nan,
            tiled=True,
            compress='deflate',
            BIGTIFF='IF_SAFER',
        )
        with rasterio.open(output, 'w', **profile) as dst:
            applied = False
            if filtering['enabled']:
                applied = _write_filtered_coherence(
                    data, dst, filtering, interferogram
                )
            else:
                for row in range(0, shape[0], lines_per_block):
                    end = min(row + lines_per_block, shape[0])
                    # Default HDF5 fillvalue=0 is not declared nodata: preserve
                    # zero unless the dataset explicitly marks it _FillValue.
                    values = _read_coherence_window(
                        data, row, end, 0, shape[1]
                    )
                    dst.write(
                        values, 1, window=Window(0, row, shape[1], end - row)
                    )
            dst.update_tags(GUNW_COHERENCE_FILTER_APPLIED=str(applied))
    return pol


def _mosaic_native_coherence(
    native_paths,
    reference_path,
    output_path,
    options,
    filtered=False,
    raw=False,
):
    """Align and merge the configured layer or the separate raw layer."""
    with ExitStack() as stack:
        ref = stack.enter_context(rasterio.open(reference_path))
        if raw and (
            abs(ref.transform.a) < 19.9 or abs(ref.transform.e) < 19.9
        ):
            raise ValueError(
                'Raw coherence support requires a processing grid of 20 m or '
                'coarser; finer grids duplicate native samples.'

            )
        profile = ref.profile.copy()
        profile.update(
            count=1,
            dtype='float32',
            nodata=np.nan,
            compress='deflate',
            BIGTIFF='IF_SAFER',
        )
        views = []
        for native in native_paths:
            src = stack.enter_context(rasterio.open(native))
            views.append(
                stack.enter_context(
                    WarpedVRT(
                        src,
                        crs=ref.crs,
                        transform=ref.transform,
                        width=ref.width,
                        height=ref.height,
                        nodata=np.nan,
                        resampling=(
                            Resampling.nearest
                            if raw
                            else Resampling[options.resampling]
                        ),
                    )
                )
            )
        dst = stack.enter_context(rasterio.open(output_path, 'w', **profile))
        dst.update_tags(
            GUNW_COHERENCE_FILTER_APPLIED=str(filtered),
            GUNW_COHERENCE_RAW_INPUT=str(raw),
            GUNW_COHERENCE_FILTER_SETTINGS=json.dumps(
                {'enabled': False}
                if raw
                else coherence_filter_options(options)
            ),
        )
        has_data = False
        for _, window in dst.block_windows(1):
            shape = (int(window.height), int(window.width))
            total = np.zeros(shape, dtype=np.float32)
            count = np.zeros(shape, dtype=np.uint32)
            for view in views:
                if (raw or options.mosaic_mode == 'first') and np.all(count):
                    break
                values = view.read(1, window=window)
                valid = np.isfinite(values) & (values >= 0) & (values <= 1)
                if raw or options.mosaic_mode == 'first':
                    valid &= count == 0
                total[valid] += values[valid]
                count[valid] += 1
            valid = count > 0
            has_data |= bool(valid.any())
            output = np.full(shape, np.nan, dtype=np.float32)
            np.divide(total, count, out=output, where=valid)
            dst.write(output, 1, window=window)
        if not has_data:
            raise ValueError(
                'Supplied GUNW coherence has no valid overlap with the GCOV '
                'mosaic.'

            )


def mosaic(cfg, reference_path, guide_path=None):
    """Resample each GUNW to the exact GCOV mosaic grid, then merge."""

    use_bcc = requested(cfg)
    if not (
        enabled(cfg, 'fuzzy')
        or enabled(cfg, 'landcover_mask')
        or use_bcc
        or clip7_requested(cfg)
    ):
        return
    iv_cfg = cfg.groups.processing.inundated_vegetation
    bcc_options = iv_cfg.backscatter_coherence_contrast
    if (
        use_bcc
        and bcc_options.detector != 'rectangle'
        and not cfg.groups.processing.gunw_coherence.filter.enabled
    ):
        raise ValueError(
            'BCC IV requires gunw_coherence.filter.enabled: true.'
        )
    options = cfg.groups.processing.gunw_coherence
    filtering = coherence_filter_options(options)
    guided = filtering.get('method') == 'adaptive_guided'
    guided_applied = False
    native_options = copy.deepcopy(options)
    if use_bcc and bcc_options.polarization != 'auto':
        if options.polarization not in ('auto', bcc_options.polarization):
            raise ValueError('BCC and GUNW polarization selections conflict.')
        native_options.polarization = bcc_options.polarization
    if guided:
        native_options.filter = SimpleNamespace(enabled=False)
    scratch = cfg.groups.product_path_group.scratch_path
    inputs = cfg.groups.input_file_group
    paths = tuple(sorted(set(inputs.input_file_path + inputs.gunw_file_path)))
    if getattr(inputs, '_gunw_match_paths', None) == paths:
        matches = inputs._gunw_matches
    else:
        _, _, matches = split_inputs(paths)
    # An interrupted/failed rerun must not leave previous usage marked valid.
    Path(_status_path(cfg)).unlink(missing_ok=True)
    records = []
    use_raw = _needs_raw_support(cfg)
    with TemporaryDirectory(prefix='gunw_', dir=scratch) as temporary:
        native_paths = []
        raw_paths = []
        for index, path in enumerate(inputs.gunw_file_path):
            native = os.path.join(temporary, f'{index}.tif')
            pol = extract_coherence(
                path,
                native,
                native_options,
                matches[path],
                cfg.groups.processing.mosaic.read_row_blk_size,
                require_native_20m=use_raw,
                processing_pols=cfg.groups.processing.polarizations,
            )
            native_paths.append(native)
            with rasterio.open(native) as src:
                filtered = (
                    src.tags().get('GUNW_COHERENCE_FILTER_APPLIED') == 'True'
                )
            records.append(
                {
                    'path': path,
                    'polarization': pol,
                    'gcov': matches[path],
                    'filtered': filtered,
                }
            )
            if use_raw:
                raw_native = native
                if coherence_filter_options(native_options)['enabled']:
                    raw_native = os.path.join(temporary, f'{index}_raw.tif')
                    raw_options = copy.deepcopy(native_options)
                    raw_options.filter = SimpleNamespace(enabled=False)
                    extract_coherence(
                        path,
                        raw_native,
                        raw_options,
                        matches[path],
                        cfg.groups.processing.mosaic.read_row_blk_size,
                        require_native_20m=True,
                        processing_pols=cfg.groups.processing.polarizations,
                    )
                raw_paths.append(raw_native)
        _mosaic_native_coherence(
            native_paths,
            reference_path,
            raster_path(cfg),
            options,
            filtered=any(item['filtered'] for item in records),
        )
        if use_raw:
            _mosaic_native_coherence(
                raw_paths,
                reference_path,
                raw_raster_path(cfg),
                options,
                raw=True,
            )
        # Keep separate evidence when a collection mixes horizontal/vertical
        # frames. BCC must never compare HH power against VV coherence.
        selected_pols = sorted({item['polarization'] for item in records})
        per_pol_paths = []
        for pol in selected_pols:
            separate = len(selected_pols) > 1 and (
                use_bcc
                or guided
                or clip7_requested(cfg)
                or (
                    enabled(cfg, 'landcover_mask')
                    and landcover_mask_options(options.landcover_mask)[
                        'method'
                    ]
                    == 'db_weight'
                )
            )
            target = raster_path(cfg, pol) if separate else raster_path(cfg)
            indices = [
                i
                for i, item in enumerate(records)
                if item['polarization'] == pol
            ]
            if separate:
                _mosaic_native_coherence(
                    [native_paths[i] for i in indices],
                    reference_path,
                    target,
                    options,
                    filtered=any(records[i]['filtered'] for i in indices),
                )
                if use_raw:
                    _mosaic_native_coherence(
                        [raw_paths[i] for i in indices],
                        reference_path,
                        raw_raster_path(cfg, pol),
                        options,
                        raw=True,
                    )
            if guided:
                selected_guide = guide_path
                if selected_guide is None:
                    selection = filtering['guide_polarization']
                    guide_pol = resolve_copol(
                        cfg, pol if selection == 'auto' else selection
                    )
                    mosaic_prefix = cfg.groups.processing.mosaic.mosaic_prefix
                    selected_guide = os.path.join(
                        scratch, f'{mosaic_prefix}_{guide_pol}.tif'
                    )
                if not os.path.isfile(selected_guide):
                    raise FileNotFoundError(
                        f'Missing GCOV guide mosaic: {selected_guide}'
                    )
                guided_output = os.path.join(temporary, f'guided_{pol}.tif')
                guided_applied |= write_guided_coherence(
                    target, selected_guide, guided_output, filtering
                )
                os.replace(guided_output, target)
            per_pol_paths.append(target)
        if guided and len(per_pol_paths) > 1:
            _mosaic_native_coherence(
                per_pol_paths,
                reference_path,
                raster_path(cfg),
                options,
                filtered=guided_applied,
            )
    with open(_status_path(cfg), 'w') as stream:
        json.dump(
            {
                'sources': records,
                'options': _mosaic_options(cfg),
                'guided_filter_applied': guided_applied,
                'fuzzy': {},
                'landcover_mask': {},
            },
            stream,
            indent=2,
        )
    logger.info('GUNW coherence aligned to GCOV: %s', raster_path(cfg))


def check_grid(cfg, reference_path, raw=False, polarization=None):
    """Catch missing/stale or misaligned intermediate rasters before use."""
    path = (
        raw_raster_path(cfg, polarization)
        if raw
        else raster_path(cfg, polarization)
    )
    with (
        rasterio.open(path) as coherence,
        rasterio.open(reference_path) as ref,
    ):
        if (
            coherence.shape != ref.shape
            or coherence.crs != ref.crs
            or coherence.transform != ref.transform
        ):
            raise ValueError(
                'GUNW coherence and processing raster grids differ; rerun '
                'mosaic.'

            )
        if raw and coherence.tags().get('GUNW_COHERENCE_RAW_INPUT') != 'True':
            raise ValueError(
                'Raw support requires the separate unsmoothed coherence '
                'mosaic; rerun mosaic.'

            )
    with open(_status_path(cfg)) as stream:
        status = json.load(stream)
    current = set(cfg.groups.input_file_group.gunw_file_path)
    if {item['path'] for item in status['sources']} != current:
        raise ValueError('GUNW coherence inputs changed; rerun mosaic.')
    previous_options = dict(status.get('options', {}))
    # Old unfiltered intermediates remain valid while filtering is disabled.
    previous_options.setdefault('filter', {'enabled': False})
    previous_options.setdefault('raw_support', False)
    if previous_options != _mosaic_options(cfg):
        raise ValueError(
            'GUNW coherence mosaic options changed; rerun mosaic.'
        )


def combine_fuzzy(original, intensity_membership, coherence, options, zmf):
    """Add low-coherence water membership; missing coherence is neutral.

    The existing intensity contribution remains 0.5. Coherence is added as
    a fourth equally weighted ancillary membership (HAND, slope, reference
    water, coherence). This helper receives the existing mean result.
    """
    valid = np.isfinite(coherence) & (coherence >= 0) & (coherence <= 1)
    result = original.copy()
    membership = zmf(coherence, options.member_min, options.member_max)
    ancillary = (original - intensity_membership * 0.5) * 2
    updated = (
        intensity_membership * 0.5 + (ancillary * 3 + membership) / 4 * 0.5
    )
    result[valid] = updated[valid]
    return result


def coherent_land_membership(
    coherence,
    backscatter_db,
    backscatter_anchors=(-16.0, -8.0),
    coherence_thresholds=(0.3, 0.6),
    transition_width=0.1,
):
    """Backscatter-dependent coherence evidence; output within [0, 1]."""
    coherence = np.asarray(coherence, dtype=float)
    backscatter_db = np.asarray(backscatter_db, dtype=float)

    if coherence.shape != backscatter_db.shape:
        raise ValueError("Both inputs must have the same shape.")
    if transition_width <= 0:
        raise ValueError("transition_width must be positive.")

    # Between anchors: linear interpolation.
    # Outside anchors: retain the nearest endpoint threshold.
    threshold = np.interp(
        backscatter_db,
        backscatter_anchors,
        coherence_thresholds,
    )

    # threshold - width -> 0
    # threshold         -> 0.5
    # threshold + width -> 1
    t = np.clip(
        (coherence - threshold + transition_width) / (2 * transition_width),
        0,
        1,
    )
    membership = t**2 * (3 - 2 * t)

    valid = (
        np.isfinite(coherence)
        & (coherence >= 0)
        & (coherence <= 1)
        & np.isfinite(backscatter_db)
    )

    return np.where(valid, membership, np.nan).astype("float32")


def worldcover_threshold_map(landcover, options):
    default = float(options.threshold)
    if not np.isfinite(default) or not 0 <= default <= 1:
        raise ValueError('Default coherence threshold must be within [0, 1].')
    result = np.full(landcover.shape, default, dtype=float)
    seen = set()
    overrides = getattr(options, 'worldcover_thresholds', [])
    if overrides and getattr(options, 'method', 'threshold') == 'db_weight':
        raise ValueError(
            'worldcover_thresholds cannot be combined with db_weight.'
        )
    for item in overrides:
        code, value = item.class_code, float(item.threshold)
        if code in seen or code not in options.worldcover_classes:
            raise ValueError(
                f'Duplicate or unselected WorldCover class: {code}'
            )
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(
                f'Invalid coherence threshold for WorldCover {code}'
            )
        result[landcover == code] = value
        seen.add(code)
    return result


def high_coherence_mask(coherence, landcover, options):
    return (
        np.isfinite(coherence)
        & (coherence >= worldcover_threshold_map(landcover, options))
        & (coherence <= 1)
        & np.isin(landcover, options.worldcover_classes)
    )


def coherence_support_mask(coherence, landcover, options):
    """Require a high raw center plus high-coherence support in target classes.

    raw_support counts the exact center WorldCover class; raw_support_pooled
    combines all selected classes into one group. The center is included.
    Support counts high / valid group samples, while coverage counts valid
    group samples / full window area (including off-image/missing pixels).
    """
    settings = landcover_mask_options(options)
    if settings['method'] not in RAW_SUPPORT_METHODS:
        raise ValueError(
            'coherence_support_mask requires a raw support method.'
        )
    if coherence.ndim != 2 or coherence.shape != landcover.shape:
        raise ValueError(
            'Raw coherence and landcover must have matching 2-D shapes.'
        )
    threshold_map = worldcover_threshold_map(landcover, options)
    size = settings['window_size']
    kernel = np.ones((size, size), dtype=np.int32)
    valid = np.isfinite(coherence) & (coherence >= 0) & (coherence <= 1)
    reject = np.zeros(coherence.shape, dtype=bool)
    support = np.full(coherence.shape, np.nan, dtype=np.float32)
    coverage = np.full(coherence.shape, np.nan, dtype=np.float32)
    if settings['method'] == 'raw_support_pooled':
        groups = (np.isin(landcover, options.worldcover_classes),)
    else:
        groups = (
            landcover == code for code in set(options.worldcover_classes)
        )
    for group in groups:
        center = valid & group
        if not center.any():
            continue
        count = convolve(
            center.astype(np.int32), kernel, mode='constant', cval=0
        )
        high = center & (coherence >= threshold_map)
        high_count = convolve(
            high.astype(np.int32), kernel, mode='constant', cval=0
        )
        fraction = np.zeros(coherence.shape, dtype=np.float64)
        np.divide(high_count, count, out=fraction, where=count > 0)
        support[center] = fraction[center]
        coverage[center] = count[center] / size**2
        reject |= (
            high
            & (count >= settings['min_valid_fraction'] * size**2)
            & (fraction + 1e-12 >= settings['support_fraction'])
        )
    return reject, support, coverage


def mask_water(cfg, water_path, landcover_path, record=True):
    """Remove selected coherent land pixels from the intermediate water map."""
    options = cfg.groups.processing.gunw_coherence.landcover_mask
    settings = landcover_mask_options(options)
    use_db_weight = settings['method'] == 'db_weight'
    use_raw = settings['method'] in RAW_SUPPORT_METHODS
    separate_pol = None
    if use_db_weight:
        with open(_status_path(cfg)) as stream:
            source_pols = {
                item['polarization'] for item in json.load(stream)['sources']
            }
        selected = resolve_copol(
            cfg,
            settings['backscatter_polarization'],
            available=source_pols & set(cfg.groups.processing.polarizations),
        )
        separate_pol = selected if len(source_pols) > 1 else None
    check_grid(cfg, water_path, raw=use_raw, polarization=separate_pol)
    used = False
    removed_count = 0
    pad = settings['window_size'] // 2 if use_raw else 0
    pol_key = '_'.join(cfg.groups.processing.polarizations)
    diagnostic_paths = {
        'support': os.path.join(
            cfg.groups.product_path_group.scratch_path,
            f'gunw_coherence_support_{pol_key}.tif',
        ),
        'coverage': os.path.join(
            cfg.groups.product_path_group.scratch_path,
            f'gunw_coherence_support_coverage_{pol_key}.tif',
        ),
        'removed': os.path.join(
            cfg.groups.product_path_group.scratch_path,
            f'gunw_coherence_removed_water_{pol_key}.tif',
        ),
    }
    with (
        TemporaryDirectory(
            prefix='gunw_mask_', dir=os.path.dirname(water_path)
        ) as temporary,
        ExitStack() as stack,
    ):
        water = stack.enter_context(rasterio.open(water_path))
        landcover = stack.enter_context(rasterio.open(landcover_path))
        coherence = stack.enter_context(
            rasterio.open(
                raw_raster_path(cfg, separate_pol)
                if use_raw
                else raster_path(cfg, separate_pol)
            )
        )
        if use_db_weight:
            scratch = cfg.groups.product_path_group.scratch_path
            prefix = cfg.groups.processing.mosaic.mosaic_prefix
            pol = selected
            gcov_path = os.path.join(scratch, f'{prefix}_{pol}.tif')
            gcov = stack.enter_context(rasterio.open(gcov_path))

            if (
                gcov.shape != water.shape
                or gcov.transform != water.transform
                or gcov.crs != water.crs
            ):
                raise ValueError(
                    f'GCOV mosaic and water mask grids differ: {gcov_path}'
                )
        if (
            landcover.shape != water.shape
            or landcover.transform != water.transform
            or landcover.crs != water.crs
        ):
            raise ValueError('Landcover and intermediate water grids differ.')
        output = os.path.join(temporary, 'water.tif')
        profile = water.profile.copy()
        profile.update(driver='GTiff', BIGTIFF='IF_SAFER')
        dst = stack.enter_context(rasterio.open(output, 'w', **profile))
        dst.update_tags(**water.tags())
        diagnostics = {}
        previous_removed = None

        # record=False: keep the pixels removed in the earlier pass as well
        if not record and os.path.exists(diagnostic_paths['removed']):
            previous_removed = stack.enter_context(
                rasterio.open(diagnostic_paths['removed'])
            )

            if (
                previous_removed.shape != water.shape
                or previous_removed.transform != water.transform
                or previous_removed.crs != water.crs
            ):
                raise ValueError(
                    'Previous coherence removal mask and water grids differ.'
                )

        # Always save the removed-water mask, for every method.
        diagnostic_keys = ['removed']

        # support/coverage are computed only for the raw-support methods.
        if use_raw and settings['save_diagnostics']:
            diagnostic_keys.extend(['support', 'coverage'])

        for key in diagnostic_keys:
            diagnostic_profile = profile.copy()
            diagnostic_profile.update(
                count=1,
                dtype='uint8' if key == 'removed' else 'float32',
                nodata=255 if key == 'removed' else np.nan,
            )

            diagnostics[key] = stack.enter_context(
                rasterio.open(
                    os.path.join(temporary, key + '.tif'),
                    'w',
                    **diagnostic_profile,
                )
            )
        for _, window in water.block_windows(1):
            values = water.read(1, window=window)
            row, col = int(window.row_off), int(window.col_off)
            bottom, right = row + int(window.height), col + int(window.width)
            r0, c0 = max(0, row - pad), max(0, col - pad)
            r1, c1 = min(water.height, bottom + pad), min(
                water.width, right + pad
            )
            read_window = Window(c0, r0, c1 - c0, r1 - r0)
            inner = (slice(row - r0, bottom - r0), slice(col - c0, right - c0))
            coh = coherence.read(1, window=read_window)
            lc = landcover.read(1, window=read_window)
            if use_raw:
                mask, support, coverage = coherence_support_mask(
                    coh, lc, options
                )

            elif use_db_weight:
                power = gcov.read(1, window=read_window, masked=True)
                power = power.astype(np.float32).filled(np.nan)

                backscatter_db = np.full(power.shape, np.nan, dtype=np.float32)
                valid_power = np.isfinite(power) & (power > 0)
                backscatter_db[valid_power] = 10.0 * np.log10(
                    power[valid_power]
                )

                membership = coherent_land_membership(
                    coherence=coh,
                    backscatter_db=backscatter_db,
                    backscatter_anchors=settings['backscatter_anchors'],
                    coherence_thresholds=settings['coherence_thresholds'],
                    transition_width=settings['transition_width'],
                )

                mask = (
                    np.isfinite(membership)
                    & (membership >= settings['membership_threshold'])
                    & np.isin(lc, options.worldcover_classes)
                )

            else:
                mask = high_coherence_mask(coh, lc, options)
            valid = (
                np.isfinite(coh[inner])
                & (coh[inner] >= 0)
                & (coh[inner] <= 1)
                & np.isin(lc[inner], options.worldcover_classes)
                & (values == 1)
            )
            if use_db_weight:
                valid &= np.isfinite(membership[inner])

            used |= bool(valid.any())
            removed = (values == 1) & mask[inner]
            removed_count += int(removed.sum())
            if diagnostics:
                if 'support' in diagnostics:
                    diagnostics['support'].write(
                        support[inner], 1, window=window
                    )
                    diagnostics['coverage'].write(
                        coverage[inner], 1, window=window
                    )

                changed = removed.astype(np.uint8)

                if previous_removed is not None:
                    changed |= previous_removed.read(1, window=window) == 1

                changed[(values != 0) & (values != 1)] = 255

                diagnostics['removed'].write(changed, 1, window=window)
            values[removed] = 0
            dst.write(values, 1, window=window)
        # A separate output also supports COG inputs without breaking their
        # layout through in-place updates.
        stack.close()
        os.replace(output, water_path)
        for key in diagnostics:
            os.replace(
                os.path.join(temporary, key + '.tif'), diagnostic_paths[key]
            )
    if record:
        record_usage(cfg, 'landcover_mask', used)
    logger.info(
        'Coherence landcover rejection (%s): removed %d water pixels',
        settings['method'],
        removed_count,
    )


def metadata(cfg, gcov_paths):
    """Record actual stage usage.

    This is recorded separately from the presence of supplied files.
    """
    result = {
        'GUNW_COHERENCE_USED': False,
        'GUNW_COHERENCE_FUZZY_USED': False,
        'GUNW_COHERENCE_LANDCOVER_MASK_USED': False,
        'GUNW_COHERENCE_FILTER_APPLIED': False,
        'GUNW_COHERENCE_RAW_SUPPORT_USED': False,
    }

    iv_method = (
        (
            'backscatter_coherence_contrast'
            if requested(cfg)
            else 'dual_pol_ratio'
        )
        if iv_enabled(cfg)
        else 'disabled'
    )
    # GUNW_INPUT_PROVIDED and GUNW_USED are written for every run, so that
    # each WTR/BWTR/CONF/DIAG GeoTIFF records whether GUNW was used.
    # GUNW_USED is True only if GUNW coherence actually changed this tile
    # (fuzzy, landcover mask or BCC inundated vegetation).
    gunw_provided = bool(
        getattr(cfg.groups.input_file_group, 'gunw_file_path', [])
    )
    # GCOV-only run: do not add GUNW_COHERENCE_* keys to the product metadata.
    if not gunw_provided:
        return {
            'IV_METHOD': iv_method,
            'GUNW_INPUT_PROVIDED': False,
            'GUNW_USED': False,
        }
    result['IV_METHOD'] = iv_method
    result['GUNW_INPUT_PROVIDED'] = True
    result['GUNW_USED'] = False
    if not (
        enabled(cfg, 'fuzzy')
        or enabled(cfg, 'landcover_mask')
        or requested(cfg)
    ):
        return result
    with open(_status_path(cfg)) as stream:
        status = json.load(stream)
    sources = [
        item
        for item in status['sources']
        if set(item['gcov']) & set(gcov_paths)
    ]
    fuzzy = bool(
        enabled(cfg, 'fuzzy') and sources and any(status['fuzzy'].values())
    )
    masking = bool(
        enabled(cfg, 'landcover_mask')
        and sources
        and any(status['landcover_mask'].values())
    )
    options = cfg.groups.processing.gunw_coherence
    filtering = coherence_filter_options(options)
    mask_settings = landcover_mask_options(options.landcover_mask)
    bcc_used = bool(sources and any(status.get('bcc_iv', {}).values()))
    raw_support = bool(
        masking and mask_settings['method'] in RAW_SUPPORT_METHODS
    )
    filter_applied = bool(
        (bcc_used or fuzzy or (masking and not raw_support))
        and (
            any(item.get('filtered', False) for item in sources)
            or (sources and status.get('guided_filter_applied', False))
        )
    )
    result.update(
        {
            'GUNW_USED': fuzzy or masking or bcc_used,
            'GUNW_COHERENCE_USED': fuzzy or masking or bcc_used,
            'GUNW_COHERENCE_BCC_IV_USED': bcc_used,
            'GUNW_COHERENCE_FUZZY_USED': fuzzy,
            'GUNW_COHERENCE_LANDCOVER_MASK_USED': masking,
            'GUNW_COHERENCE_SOURCE': options.source,
            'GUNW_COHERENCE_FREQUENCY': options.frequency,
            'GUNW_COHERENCE_INPUTS': ','.join(
                Path(item['path']).name for item in sources
            ),
            'GUNW_COHERENCE_POLARIZATIONS': ','.join(
                sorted({item['polarization'] for item in sources})
            ),
            'GUNW_COHERENCE_RESAMPLING': options.resampling,
            'GUNW_COHERENCE_MOSAIC_MODE': options.mosaic_mode,
            'GUNW_COHERENCE_FUZZY_MEMBER_MIN': options.fuzzy.member_min,
            'GUNW_COHERENCE_FUZZY_MEMBER_MAX': options.fuzzy.member_max,
            'GUNW_COHERENCE_HIGH_THRESHOLD': options.landcover_mask.threshold,
            'GUNW_COHERENCE_WORLDCOVER_CLASSES': ','.join(
                map(str, options.landcover_mask.worldcover_classes)
            ),
            'GUNW_COHERENCE_FILTER_APPLIED': filter_applied,
            'GUNW_COHERENCE_FILTER_SETTINGS': json.dumps(filtering),
            'GUNW_COHERENCE_RAW_SUPPORT_USED': raw_support,
            'GUNW_COHERENCE_LANDCOVER_SETTINGS': json.dumps(mask_settings),
            'GUNW_COHERENCE_LANDCOVER_INPUT': (
                'raw_nearest_first' if raw_support else 'configured_mosaic'
            ),
        }
    )
    return result


def _validate_guided_parameters(
    small_size, large_size, eps, edge_scale, min_valid_fraction, guide_limits
):
    for name, value in (
        ('small_size', small_size),
        ('large_size', large_size),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 3
            or value % 2 != 1
        ):
            raise ValueError(f'{name} must be an odd integer >= 3.')
    if large_size < small_size:
        raise ValueError('large_size must be >= small_size.')
    for name, value in (('eps', eps), ('edge_scale', edge_scale)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and > 0.')
    if not np.isfinite(min_valid_fraction) or not 0 < min_valid_fraction <= 1:
        raise ValueError('min_valid_fraction must be within (0,1].')
    if (
        len(guide_limits) != 2
        or not np.isfinite(guide_limits).all()
        or guide_limits[1] <= guide_limits[0]
    ):
        raise ValueError(
            'guide_limits must contain two increasing finite values.'
        )


def adaptive_guided_coherence(
    coherence,
    guide_db,
    small_size=3,
    large_size=9,
    eps=0.03**2,
    edge_scale=0.05,
    min_valid_fraction=0.5,
    guide_limits=(-30, -5),
    return_applied=False,
):
    """GCOV-guided smoothing; preserve raw values without sufficient support.

    Inputs must share a 2-D grid. Window sizes are measured on that grid.
    Returns filtered coherence and large-window weight. With return_applied,
    also returns a boolean mask of pixels where a supported model was used.
    """
    _validate_guided_parameters(
        small_size,
        large_size,
        eps,
        edge_scale,
        min_valid_fraction,
        guide_limits,
    )
    coherence = np.asarray(coherence, dtype=np.float64)
    guide_db = np.asarray(guide_db, dtype=np.float64)
    if coherence.ndim != 2 or coherence.shape != guide_db.shape:
        raise ValueError(
            'coherence and guide_db must have matching 2-D shapes.'
        )
    raw_valid = np.isfinite(coherence) & (coherence >= 0) & (coherence <= 1)
    valid = raw_valid & np.isfinite(guide_db)
    lo, hi = guide_limits
    # Replace invalid inputs before arithmetic, preventing NaN contamination.
    guide = np.where(valid, np.clip((guide_db - lo) / (hi - lo), 0, 1), 0)
    values = np.where(valid, coherence, 0)

    def box(array, size):
        return uniform_filter(array, size=size, mode='constant', cval=0.0)

    def local_model(size):
        coverage = box(valid.astype(np.float64), size)
        denominator = np.maximum(coverage, 1e-12)

        def mean(array):
            return box(np.where(valid, array, 0), size) / denominator

        mean_i, mean_p = mean(guide), mean(values)
        var_i = np.maximum(mean(guide * guide) - mean_i**2, 0)
        cov_ip = mean(guide * values) - mean_i * mean_p
        a = cov_ip / (var_i + eps)
        b = mean_p - a * mean_i
        supported = valid & (coverage >= min_valid_fraction)
        coefficient_coverage = box(supported.astype(np.float64), size)
        coefficient_denominator = np.maximum(coefficient_coverage, 1e-12)
        mean_a = box(np.where(supported, a, 0), size) / coefficient_denominator
        mean_b = box(np.where(supported, b, 0), size) / coefficient_denominator
        usable = supported & (coefficient_coverage >= min_valid_fraction)
        estimate = np.where(usable, mean_a * guide + mean_b, values)
        return estimate, mean_p, var_i, usable

    small, pilot, variance, small_ok = local_model(small_size)
    large, _, _, large_ok = local_model(large_size)
    homogeneity = edge_scale**2 / (variance + edge_scale**2)
    weight = homogeneity * (1 - np.clip(pilot, 0, 1)) ** 2
    weight = np.where(small_ok & large_ok, weight, 0)
    estimate = (1 - weight) * small + weight * large
    outside = small_ok & ((estimate < 0) | (estimate > 1))
    logger.debug(
        'Guided filter out-of-range before clipping: %d pixels', outside.sum()
    )
    result = np.where(small_ok, np.clip(estimate, 0, 1), coherence)
    result[~raw_valid] = np.nan
    weight[~valid] = np.nan
    outputs = (result.astype(np.float32), weight.astype(np.float32))
    return (*outputs, small_ok) if return_applied else outputs


def write_guided_coherence(coherence_path, guide_path, output_path, settings):
    """Apply guided filtering in padded blocks on the aligned mosaic grid.

    linear means linear power, converted with 10*log10, not amplitude.
    Output must be a different file from both inputs.
    """
    output_real = os.path.realpath(output_path)
    if output_real in (
        os.path.realpath(coherence_path),
        os.path.realpath(guide_path),
    ):
        raise ValueError('Guided output must differ from both input files.')
    size = settings['block_size']
    if (
        isinstance(size, bool)
        or not isinstance(size, (int, np.integer))
        or size < 1
    ):
        raise ValueError('block_size must be a positive integer.')
    _validate_guided_parameters(
        settings['small_size'],
        settings['large_size'],
        settings['eps'],
        settings['edge_scale'],
        settings['min_valid_fraction'],
        settings['guide_limits'],
    )
    pad = max(settings['block_pad'], settings['large_size'] - 1)
    units = settings['guide_units']
    if units not in ('linear', 'db'):
        raise ValueError('guide_units must be linear or db.')
    with (
        rasterio.open(coherence_path) as src,
        rasterio.open(guide_path) as guide_src,
    ):
        if (
            src.shape != guide_src.shape
            or src.crs != guide_src.crs
            or src.transform != guide_src.transform
        ):
            raise ValueError(
                'Coherence and GCOV guide must have identical grids.'
            )
        profile = src.profile.copy()
        profile.update(
            driver='GTiff',
            count=1,
            dtype='float32',
            nodata=np.nan,
            BIGTIFF='IF_SAFER',
        )
        applied = False
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.update_tags(**src.tags())
            for row in range(0, src.height, size):
                bottom = min(row + size, src.height)
                for col in range(0, src.width, size):
                    right = min(col + size, src.width)
                    r0, r1 = max(0, row - pad), min(src.height, bottom + pad)
                    c0, c1 = max(0, col - pad), min(src.width, right + pad)
                    read_window = Window(c0, r0, c1 - c0, r1 - r0)
                    inner = (
                        slice(row - r0, bottom - r0),
                        slice(col - c0, right - c0),
                    )
                    coh = (
                        src.read(1, window=read_window, masked=True)
                        .astype('float64')
                        .filled(np.nan)
                    )
                    guide = (
                        guide_src.read(1, window=read_window, masked=True)
                        .astype('float64')
                        .filled(np.nan)
                    )
                    if units == 'linear':
                        guide_db = np.full(guide.shape, np.nan)
                        valid = np.isfinite(guide) & (guide > 0)
                        guide_db[valid] = 10 * np.log10(guide[valid])
                    else:
                        guide_db = guide
                    filtered, _, evaluated = adaptive_guided_coherence(
                        coh,
                        guide_db,
                        small_size=settings['small_size'],
                        large_size=settings['large_size'],
                        eps=settings['eps'],
                        edge_scale=settings['edge_scale'],
                        min_valid_fraction=settings['min_valid_fraction'],
                        guide_limits=settings['guide_limits'],
                        return_applied=True,
                    )
                    dst.write(
                        filtered[inner],
                        1,
                        window=Window(col, row, right - col, bottom - row),
                    )
                    applied |= bool(evaluated[inner].any())
            dst.update_tags(
                GUNW_COHERENCE_FILTER_APPLIED=str(applied),
                GUNW_COHERENCE_RAW_INPUT='False',
                GUNW_COHERENCE_FILTER_SETTINGS=json.dumps(settings),
                GUNW_COHERENCE_GUIDE=os.path.basename(guide_path),
                GUNW_COHERENCE_FILTER_GRID='processing',
            )
    return applied


def compare_filters(cfg, reference_path):
    """Build seven isolated coherence variants and a histogram report.

    This is an opt-in coherence comparison only: no fuzzy/classification
    stages are executed and the normal workflow mosaic is not overwritten.
    Every variant reads its GUNW inputs independently.
    """
    if not getattr(cfg.groups.input_file_group, 'gunw_file_path', []):
        raise ValueError('--compare-filters requires GUNW inputs.')
    root = (
        Path(cfg.groups.product_path_group.scratch_path)
        / 'coherence_filter_comparison'
    )
    reference_path = os.path.abspath(reference_path)
    with rasterio.open(reference_path):
        pass
    variants = [('raw_20m', None, 3), ('bregman', 'bregman', 3)]
    variants += [
        (f'{method}_{size}x{size}', method, size)
        for method in ('magnitude_mean', 'complex_mean')
        for size in (3, 5)
    ]
    variants.append(('adaptive_guided', 'adaptive_guided', 3))
    base_filter = getattr(cfg.groups.processing.gunw_coherence, 'filter', None)
    guided_config = getattr(base_filter, 'adaptive_guided', None)
    guide_pol = resolve_copol(
        cfg, getattr(guided_config, 'guide_polarization', 'auto')
    )
    comparison_guide = os.path.abspath(
        os.path.join(
            cfg.groups.product_path_group.scratch_path,
            f'{cfg.groups.processing.mosaic.mosaic_prefix}_{guide_pol}.tif',
        )
    )
    if not os.path.isfile(comparison_guide):
        raise FileNotFoundError(
            f'Missing GCOV guide for comparison: {comparison_guide}'
        )
    paths = {}
    for name, method, window in variants:
        case = copy.deepcopy(cfg)
        output = root / name
        output.mkdir(parents=True, exist_ok=True)
        case.groups.product_path_group.scratch_path = str(output)
        options = case.groups.processing.gunw_coherence
        options.source = 'wrappedInterferogram'
        options.fuzzy.enabled = (
            True  # enable mosaic production, not fuzzy execution
        )
        options.landcover_mask.enabled = (
            False  # comparisons are coherence-only
        )
        if not hasattr(options, 'filter'):
            options.filter = SimpleNamespace()
        options.filter.enabled = method is not None
        if method is not None:
            options.filter.method = method
            options.filter.window_size = window
            if method != 'bregman':
                options.filter.block_pad = max(
                    getattr(options.filter, 'block_pad', 32), window // 2
                )
        logger.info('Building coherence comparison variant: %s', name)
        mosaic(
            case,
            reference_path,
            guide_path=(
                comparison_guide if method == 'adaptive_guided' else None
            ),
        )
        paths[name] = raster_path(case)

    bins = np.linspace(0, 1, 101)
    delta_bins = np.linspace(-1, 1, 201)
    stats = {
        name: dict(
            n=0,
            total=0.0,
            squares=0.0,
            delta=0.0,
            below=0,
            up=0,
            down=0,
            histogram=np.zeros(100, dtype=np.int64),
            delta_histogram=np.zeros(200, dtype=np.int64),
        )
        for name in paths
    }
    with ExitStack() as stack:
        rasters = {
            name: stack.enter_context(rasterio.open(path))
            for name, path in paths.items()
        }
        for _, window in rasters['raw_20m'].block_windows(1):
            arrays = {
                name: src.read(1, window=window)
                for name, src in rasters.items()
            }
            common = np.logical_and.reduce(
                [np.isfinite(array) for array in arrays.values()]
            )
            raw = arrays['raw_20m'][common].astype(np.float64)
            for name, array in arrays.items():
                values = array[common].astype(np.float64)
                delta = values - raw
                item = stats[name]
                item['n'] += values.size
                item['total'] += float(values.sum())
                item['squares'] += float(np.square(values).sum())
                item['delta'] += float(delta.sum())
                item['below'] += int((values < 0.1).sum())
                item['up'] += int(((raw < 0.1) & (values >= 0.1)).sum())
                item['down'] += int(((raw >= 0.1) & (values < 0.1)).sum())
                item['histogram'] += np.histogram(values, bins=bins)[0]
                item['delta_histogram'] += np.histogram(
                    delta, bins=delta_bins
                )[0]
    rows = []
    for name, item in stats.items():
        n = item['n']
        if not n:
            raise ValueError('No common valid pixels for filter comparison.')
        mean = item['total'] / n
        rows.append(
            dict(
                method=name,
                n=n,
                mean=mean,
                std=np.sqrt(max(0.0, item['squares'] / n - mean**2)),
                mean_delta=item['delta'] / n,
                below_0_1_percent=100 * item['below'] / n,
                up_cross_percent=100 * item['up'] / n,
                down_cross_percent=100 * item['down'] / n,
            )
        )
    with open(root / 'metrics.csv', 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    histograms = {
        'scope': (
            'entire GCOV mosaic, same common valid pixels for all variants'
        ),
        'value_bins': bins.tolist(),
        'delta_bins': delta_bins.tolist(),
        'variants': {
            name: dict(
                path=paths[name],
                n=item['n'],
                histogram=item['histogram'].tolist(),
                delta_histogram=item['delta_histogram'].tolist(),
            )
            for name, item in stats.items()
        },
    }
    with open(root / 'histograms.json', 'w') as stream:
        json.dump(histograms, stream, indent=2)

    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    for index, (name, item) in enumerate(stats.items()):
        color = plt.colormaps['tab10'](index)
        density = item['histogram'] / item['n'] / np.diff(bins)
        axes[0].stairs(density, bins, label=name, color=color)
        axes[1].plot(
            bins,
            np.r_[0.0, np.cumsum(item['histogram']) / item['n']],
            label=name,
            color=color,
        )
        if name != 'raw_20m':
            axes[2].stairs(
                item['delta_histogram'] / item['n'] / np.diff(delta_bins),
                delta_bins,
                label=name,
                color=color,
            )
    axes[0].set(
        xlabel='Coherence / complex score',
        ylabel='Density',
        title='Value histogram',
    )
    axes[1].set(
        xlabel='Coherence / complex score',
        ylabel='Cumulative fraction',
        title='CDF',
    )
    axes[2].set(
        xlabel='Processed - raw',
        ylabel='Density',
        title='Paired change histogram',
    )
    axes[2].axvline(0, color='black', linestyle='--')
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(f'Entire mosaic: {rows[0]["n"]:,} common valid pixels')
    fig.savefig(root / 'histogram_comparison.png', dpi=160)
    plt.close(fig)
    logger.info('Coherence comparison outputs: %s', root)
    return paths


if __name__ == '__main__':
    # Rebuild coherence using an existing GCOV mosaic, without repeating GCOV
    # extraction/mosaicking. This also serves standalone stage workflows.
    from dswx_sar.nisar.dswx_ni_runconfig import RunConfig, _get_parser
    from dswx_sar.common import _generate_log

    parser = _get_parser()
    parser.add_argument(
        '--compare-filters',
        action='store_true',
        help=(
            'Build raw/Bregman/scalar/complex/guided coherence variants '
            'and histograms.'
        ),
    )
    args = parser.parse_args()
    cfg = RunConfig.load_from_yaml(args.input_yaml[0], 'dswx_ni', args)
    _generate_log.configure_log_file(cfg.groups.log_file)
    processing_cfg = cfg.groups.processing
    reference = os.path.join(
        cfg.groups.product_path_group.scratch_path,
        f'{processing_cfg.mosaic.mosaic_prefix}_'
        f'{processing_cfg.polarizations[0]}.tif',
    )
    if args.compare_filters:
        compare_filters(cfg, reference)
    else:
        mosaic(cfg, reference)
