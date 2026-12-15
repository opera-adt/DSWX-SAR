import logging
import os
import math
import shutil
import tempfile
import uuid

from collections import Counter
import rasterio
from dataclasses import dataclass
import matplotlib.pyplot as plt
import numpy as np
from osgeo import gdal, osr, ogr
from pyproj import Transformer
from scipy.signal import convolve2d
from scipy.ndimage import uniform_filter

gdal.DontUseExceptions()


np2gdal_conversion = {
  "byte": 1,
  "uint8": 1,
  "int8": 1,
  "uint16": 2,
  "int16": 3,
  "uint32": 4,
  "int32": 5,
  "float32": 6,
  "float64": 7,
  "complex64": 10,
  "complex128": 11,
}

band_assign_value_dict = {
    'nonwater': 0,
    'water': 1,  # water body
    'bright_water_fill': 2,
    'inundated_vegetation': 3,
    'partial_water': 8,
    'inundated_vegetation_conf': 5,
    'dark_land_mask': 6,
    'landcover_mask': 7,
    'coherence_mask': 9,
    'wetland_nonwater': 30,
    'wetland_water': 31,
    'wetland_bright_water_fill': 32,
    'wetland_inundated_veg': 35,
    'wetland_dark_land_mask': 36,
    'wetland_landcover_mask': 37,
    'wetland_coherence_mask': 39,
    'hand_mask': 250,
    'layover_shadow_mask': 251,
    'ocean_mask': 254,
    'no_data': 255,
}

'''
Internally, DSWx-S1 has 2 water classes;
    1. low-backscattering water
    2. high-backscattering water
There classes are collapsed into water class when
WTR layers converts to BWTR.

Low-backscattering land (dark land) is captured from
    1. masking_with_ancillary
    2. refine_with_bimodality
These classes are collapsed into no-water class
'''

collapse_wtr_classes_dict = {
    band_assign_value_dict['nonwater']: band_assign_value_dict['nonwater'],
    band_assign_value_dict['water']: band_assign_value_dict['water'],
    band_assign_value_dict['bright_water_fill']: band_assign_value_dict[
        'water'
    ],
    band_assign_value_dict['dark_land_mask']: band_assign_value_dict[
        'nonwater'
    ],
    band_assign_value_dict['landcover_mask']: band_assign_value_dict[
        'nonwater'
    ],
    band_assign_value_dict['hand_mask']: band_assign_value_dict['hand_mask'],
    band_assign_value_dict['layover_shadow_mask']: band_assign_value_dict[
        'layover_shadow_mask'
    ],
    band_assign_value_dict['inundated_vegetation']: band_assign_value_dict[
        'inundated_vegetation'
    ],
    band_assign_value_dict['no_data']: band_assign_value_dict['no_data'],
    band_assign_value_dict['ocean_mask']: band_assign_value_dict['ocean_mask'],
    band_assign_value_dict['partial_water']: band_assign_value_dict['water'],
    band_assign_value_dict['coherence_mask']: band_assign_value_dict[
        'nonwater'
    ],
}

logger = logging.getLogger('dswx_sar')


@dataclass
class Constants:
    # negligible number to avoid the zero-division warning.
    negligible_value: float = 1e-5


def get_interpreted_dswx_s1_ctable():
    """Get colortable for DSWx-S1 products

    Returns
    -------
    dswx_ctable: gdal.ColorTable
        colortable for dswx-s1 product
    """
    # create color table
    dswx_ctable = gdal.ColorTable()

    # Non-target areas for Inundated Vegetation
    # set color for each value
    # White - Not water
    dswx_ctable.SetColorEntry(band_assign_value_dict['nonwater'],
                              (255, 255, 255))
    # Blue - Water (high confidence)
    dswx_ctable.SetColorEntry(band_assign_value_dict['water'],
                              (0, 0, 255))
    # Cyan - Partial Water (high confidence)
    dswx_ctable.SetColorEntry(band_assign_value_dict['partial_water'],
                              (0, 255, 255))
    # baby blue - bright water
    dswx_ctable.SetColorEntry(band_assign_value_dict['bright_water_fill'],
                              (120, 120, 240))
    #  blue - ocean_mask
    dswx_ctable.SetColorEntry(band_assign_value_dict['ocean_mask'],
                              (50, 50, 240))
    # Red - dark land
    dswx_ctable.SetColorEntry(band_assign_value_dict['dark_land_mask'],
                              (240, 20, 20))
    # Yellow - Landcover mask
    dswx_ctable.SetColorEntry(band_assign_value_dict['landcover_mask'],
                              (200, 200, 50))
    # Magenta: water rejected by coherence
    dswx_ctable.SetColorEntry(
        band_assign_value_dict['coherence_mask'],
        (255, 0, 255),
    )
    dswx_ctable.SetColorEntry(
        band_assign_value_dict['wetland_coherence_mask'],
        (160, 0, 160),  # dark magenta
    )
    # light gray - Hand mask
    dswx_ctable.SetColorEntry(band_assign_value_dict['hand_mask'],
                              (200, 200, 200))
    # Gray - Layover/shadow mask
    dswx_ctable.SetColorEntry(band_assign_value_dict['layover_shadow_mask'],
                              (128, 128, 128))
    # Green - Inundated vegetation
    dswx_ctable.SetColorEntry(band_assign_value_dict['inundated_vegetation'],
                              (0, 255, 0))
    dswx_ctable.SetColorEntry(band_assign_value_dict['inundated_vegetation_conf'],
                              (0, 255, 0))

    # Green + gray (Medium Sea Green) - non-wetland_Inundated vegetation
    dswx_ctable.SetColorEntry(band_assign_value_dict['wetland_inundated_veg'],
                              (50, 177, 50))
    # Target areas for Inundated Vegetation
    dswx_ctable.SetColorEntry(band_assign_value_dict['wetland_nonwater'],
                              (0, 100, 0))
    # Blue - Water (high confidence)
    dswx_ctable.SetColorEntry(band_assign_value_dict['wetland_water'],
                              (0, 50, 127))
    # Steel Teal - bright water
    dswx_ctable.SetColorEntry(band_assign_value_dict['wetland_bright_water_fill'],
                              (60, 110, 120))
    # Sepia - dark land
    dswx_ctable.SetColorEntry(band_assign_value_dict['wetland_dark_land_mask'],
                              (120, 60, 20))
    # Olive Drab
    dswx_ctable.SetColorEntry(band_assign_value_dict['wetland_landcover_mask'],
                              (100, 150, 25))

    return dswx_ctable


def get_interpreted_dswx_ni_wtr_ctable():
    """Get colortable for DSWx-S1 products

    Returns
    -------
    dswx_ctable: gdal.ColorTable
        colortable for dswx-s1 product
    """
    # create color table
    dswx_ctable = gdal.ColorTable()

    # Non-target areas for Inundated Vegetation
    # set color for each value
    # White - Not water
    dswx_ctable.SetColorEntry(band_assign_value_dict['nonwater'],
                              (255, 255, 255))
    # Blue - Water (high confidence)
    dswx_ctable.SetColorEntry(band_assign_value_dict['water'],
                              (0, 0, 255))
    # Cyan - Partial Water (high confidence)
    dswx_ctable.SetColorEntry(band_assign_value_dict['partial_water'],
                              (0, 255, 255))
    #  blue - ocean_mask
    dswx_ctable.SetColorEntry(band_assign_value_dict['ocean_mask'],
                              (50, 50, 240))
    # light gray - Hand mask
    dswx_ctable.SetColorEntry(band_assign_value_dict['hand_mask'],
                              (200, 200, 200))
    # Gray - Layover/shadow mask
    dswx_ctable.SetColorEntry(band_assign_value_dict['layover_shadow_mask'],
                              (128, 128, 128))
    # Green - Inundated vegetation
    dswx_ctable.SetColorEntry(band_assign_value_dict['inundated_vegetation'],
                              (0, 255, 0))


    return dswx_ctable


def get_interpreted_dswx_ni_conf_ctable():
    """Get colortable for DSWx-S1 products

    Returns
    -------
    dswx_ctable: gdal.ColorTable
        colortable for dswx-s1 product
    """
    # create color table
    dswx_ctable = gdal.ColorTable()

    # Non-target areas for Inundated Vegetation
    # set color for each value
    # White - Not water
    dswx_ctable.SetColorEntry(band_assign_value_dict['nonwater'],
                              (255, 255, 255))
    # Blue - Water (high confidence)
    dswx_ctable.SetColorEntry(band_assign_value_dict['water'],
                              (0, 0, 255))
    # Cyan - Partial Water (high confidence)
    dswx_ctable.SetColorEntry(band_assign_value_dict['partial_water'],
                              (0, 255, 255))
    # baby blue - bright water
    dswx_ctable.SetColorEntry(band_assign_value_dict['bright_water_fill'],
                              (120, 120, 240))
    #  blue - ocean_mask
    dswx_ctable.SetColorEntry(band_assign_value_dict['ocean_mask'],
                              (50, 50, 240))
    # Red - dark land
    dswx_ctable.SetColorEntry(band_assign_value_dict['dark_land_mask'],
                              (240, 20, 20))
    # Yellow - Landcover mask
    dswx_ctable.SetColorEntry(band_assign_value_dict['landcover_mask'],
                              (200, 200, 50))
    dswx_ctable.SetColorEntry(
        band_assign_value_dict['coherence_mask'],
        (255, 0, 255),
    )
    dswx_ctable.SetColorEntry(
        band_assign_value_dict['wetland_coherence_mask'],
        (160, 0, 160),
    )
    # light gray - Hand mask
    dswx_ctable.SetColorEntry(band_assign_value_dict['hand_mask'],
                              (200, 200, 200))
    # Gray - Layover/shadow mask
    dswx_ctable.SetColorEntry(band_assign_value_dict['layover_shadow_mask'],
                              (128, 128, 128))
    # Green - Inundated vegetation
    dswx_ctable.SetColorEntry(band_assign_value_dict['inundated_vegetation'],
                              (0, 255, 0))
    dswx_ctable.SetColorEntry(band_assign_value_dict['inundated_vegetation_conf'],
                              (0, 255, 0))

    # Green + gray (Medium Sea Green) - non-wetland_Inundated vegetation
    dswx_ctable.SetColorEntry(band_assign_value_dict['wetland_inundated_veg'],
                              (50, 177, 50))
    # Target areas for Inundated Vegetation
    dswx_ctable.SetColorEntry(band_assign_value_dict['wetland_nonwater'],
                              (0, 100, 0))
    # Blue - Water (high confidence)
    dswx_ctable.SetColorEntry(band_assign_value_dict['wetland_water'],
                              (0, 50, 127))
    # Steel Teal - bright water
    dswx_ctable.SetColorEntry(band_assign_value_dict['wetland_bright_water_fill'],
                              (60, 110, 120))
    # Sepia - dark land
    dswx_ctable.SetColorEntry(band_assign_value_dict['wetland_dark_land_mask'],
                              (120, 60, 20))
    # Olive Drab
    dswx_ctable.SetColorEntry(band_assign_value_dict['wetland_landcover_mask'],
                              (100, 150, 25))

    return dswx_ctable


def read_geotiff(input_tif_str, band_ind=None, window=None, verbose=True):
    """
    window: (xoff, yoff, xsize, ysize) in pixel coords
    """
    ds = gdal.Open(input_tif_str, gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Failed to open: {input_tif_str}")

    if band_ind is None:
        # ReadAsArray supports window args too, but be explicit for clarity
        if window is None:
            arr = ds.ReadAsArray()
        else:
            xoff, yoff, xsize, ysize = window
            arr = ds.ReadAsArray(xoff, yoff, xsize, ysize)
    else:
        band = ds.GetRasterBand(band_ind + 1)
        if window is None:
            arr = band.ReadAsArray()
        else:
            xoff, yoff, xsize, ysize = window
            arr = band.ReadAsArray(xoff, yoff, xsize, ysize)

    if verbose:
        print(f" -- Reading {input_tif_str} ... {arr.shape}")

    ds = None
    return arr


def save_raster_gdal(data, output_file, geotransform,
                     projection, scratch_dir='.',
                     datatype='float32'):
    """Save images using Gdal

    Parameters
    ----------
    data: numpy.ndarray
        Data to save into the file
    output_file: str
        full path for filename to save the DSWx-S1 file
    geotransform: gdal
        gdaltransform information
    projection: gdal
        projection object
    scratch_dir: str
        temporary file path to process COG file.
    datatype: str
        Data types to save the file.
    """
    gdal_type = np2gdal_conversion[str(datatype)]
    image_size = data.shape
    #  Set the Pixel Data (Create some boxes)
    # set geotransform
    if data.ndim == 3:
        ndim = image_size[0]
        ny = image_size[1]
        nx = image_size[2]
    elif data.ndim == 2:
        ny = image_size[0]
        nx = image_size[1]
        ndim = 1

    driver = gdal.GetDriverByName("GTiff")
    output_file_path = os.path.join(output_file)
    gdal_ds = driver.Create(output_file_path,
                            nx, ny,
                            ndim, gdal_type)
    gdal_ds.SetGeoTransform(geotransform)
    gdal_ds.SetProjection(projection)

    if data.ndim == 2:
        gdal_ds.GetRasterBand(1).WriteArray(data)
    else:
        for im_ind in range(0, ndim):
            gdal_ds.GetRasterBand(im_ind+1).WriteArray(
                np.squeeze(data[im_ind, :, :]))

    gdal_ds.FlushCache()
    gdal_ds = None
    del gdal_ds  # close the dataset (Python object and pointers)

    _save_as_cog(output_file, scratch_dir)


def save_dswx_product(wtr, output_file, geotransform,
                      projection, scratch_dir='.',
                      description=None, metadata=None,
                      is_diag=False, 
                      is_wtr=False, 
                      is_conf=False, 
                      datatype='uint8',
                      logger=None,
                      **dswx_processed_bands):
    """Save DSWx product for assigned classes with colortable

    Parameters
    ----------
    wtr: numpy.ndarray
        classified image for DSWx-S1 product
    output_file: str
        full path for filename to save the DSWx-S1 file
    geotransform: gdal
        gdaltransform information
    projection: gdal
        projection object
    scratch_dir: str
        temporary file path to process COG file.
    description: str
        description for DSWx-S1
    dswx_processed_bands
        classes to save to output
    """
    shape = wtr.shape
    driver = gdal.GetDriverByName("GTiff")
    wtr = np.asarray(wtr)
    if wtr.dtype != np.dtype(datatype):
        # Only cast if needed (this may copy)
        wtr = wtr.astype(datatype, copy=False)
    dswx_processed_bands_keys = dswx_processed_bands.keys()

    msg = f'Saving dswx product : {output_file} '
    if logger is not None:
        logger.info(msg)
    else:
        print(msg)

    band_value_dict = band_assign_value_dict
    sorted_band_keys = sorted(
        band_value_dict.keys(),
        key=lambda x: x.lower() == 'inundated_vegetation')

    for band_key in sorted_band_keys:
        key = band_key.lower()
        if key not in dswx_processed_bands_keys:
            continue
        mask = dswx_processed_bands.get(key, None)
        if mask is None:
            # Optional: log once
            if logger is not None:
                logger.debug(f"    {key} mask is None; skipping")
            continue
        if mask.dtype != np.bool_:
            mask = mask.astype(np.bool_, copy=False)
        if mask.shape != wtr.shape:
            raise ValueError(f"Mask '{key}' shape {mask.shape} != wtr shape {wtr.shape}")

        dswx_product_value = band_value_dict[band_key]
        np.putmask(wtr, mask, dswx_product_value)

        msg = f'    {band_key.lower()} found {dswx_product_value}'
        if logger is not None:
            logger.info(msg)
        else:
            print(msg)

    gdal_type = np2gdal_conversion[str(datatype)]

    create_opts = [
        "TILED=YES",
        "BLOCKXSIZE=512",
        "BLOCKYSIZE=512",
        "COMPRESS=DEFLATE",
        "PREDICTOR=2",
        "ZLEVEL=6",
        "BIGTIFF=IF_SAFER",
    ]
    if datatype in ("uint8", "byte"):
        nbits = 8
        create_opts.append("NBITS=8")
    elif datatype in ("uint16",):
        nbits = 16
        create_opts.append("NBITS=16")

    if not is_diag:
        create_opts.append("PHOTOMETRIC=PALETTE")

    if create_opts is None:
        create_opts = []
    elif isinstance(create_opts, (tuple, list)):
        # remove None and ensure all are strings
        bad = [x for x in create_opts if not isinstance(x, str)]
        if bad:
            raise TypeError(f"GTiff create_opts must be strings, found: {bad!r}")
        create_opts = [x for x in create_opts if x]  # drop empty strings
    else:
        raise TypeError(f"create_opts must be list/tuple of strings, got {type(create_opts)}: {create_opts!r}")
    gdal_ds = driver.Create(output_file,
                            shape[1], shape[0], 1, gdal_type,
                            options=create_opts)
    gdal_ds.SetGeoTransform(geotransform)
    gdal_ds.SetProjection(projection)

    gdal_band = gdal_ds.GetRasterBand(1)

    # set color table and color interpretation
    if not is_diag:
        if is_wtr:
            dswx_ctable = get_interpreted_dswx_ni_wtr_ctable()
        elif is_conf:
            dswx_ctable = get_interpreted_dswx_ni_conf_ctable()
        else:
            dswx_ctable = get_interpreted_dswx_s1_ctable()
        gdal_band.SetRasterColorTable(dswx_ctable)
        gdal_band.SetRasterColorInterpretation(
            gdal.GCI_PaletteIndex)

    gdal_band.SetNoDataValue(band_value_dict['no_data'])

    if metadata is not None:
        gdal_band.SetMetadata(metadata)

    if description is not None:
        gdal_band.SetDescription(description)

    gdal_band.WriteArray(wtr)

    gdal_band.FlushCache()
    gdal_band = None

    gdal_ds.FlushCache()
    gdal_ds = None
    del gdal_ds  # close the dataset (Python object and pointers)

    _save_as_cog(output_file, scratch_dir, nbits=nbits)


def _sanitize_nbits_for_dtype(gdal_dtype, nbits):
    """Return a GDAL-safe NBITS value for the given raster dtype."""

    if nbits is None:
        return None

    nbits = int(nbits)

    if gdal_dtype == gdal.GDT_Byte:
        # Byte is already 8-bit. NBITS=16 is invalid.
        return min(nbits, 8)

    if gdal_dtype in (gdal.GDT_UInt16, gdal.GDT_Int16):
        return min(nbits, 16)

    if gdal_dtype in (gdal.GDT_UInt32, gdal.GDT_Int32):
        return min(nbits, 32)

    # Do not use NBITS for Float32, Float64, complex, etc.
    return None


def _save_as_cog(filename,
                 scratch_dir='.',
                 logger=None,
                 flag_compress=True,
                 ovr_resamp_algorithm=None,
                 compression='DEFLATE',
                 nbits=None):
    """Save (overwrite) a GeoTIFF file as a cloud-optimized GeoTIFF.

    Parameters
    ----------
    filename: str
        GeoTIFF to be saved as a cloud-optimized GeoTIFF.
    scratch_dir: str, optional
        Temporary directory.
    ovr_resamp_algorithm: str, optional
        Resampling algorithm for overviews.
    compression: str, optional
        Compression type.
    nbits: int or None, optional
        Requested NBITS creation option. This is sanitized based on the
        raster dtype before being passed to GDAL.
    """
    if logger is None:
        logger = logging.getLogger('proteus')

    logger.info('        COG step 1: add overviews')

    gdal_ds = gdal.Open(filename, gdal.GA_Update)
    if gdal_ds is None:
        raise RuntimeError(f'Could not open file: {filename}')

    gdal_dtype = gdal_ds.GetRasterBand(1).DataType
    dtype_name = gdal.GetDataTypeName(gdal_dtype).lower()

    overviews_list = [4, 16, 64, 128]

    is_integer = 'byte' in dtype_name or 'int' in dtype_name

    if ovr_resamp_algorithm is None and is_integer:
        ovr_resamp_algorithm = 'NEAREST'
    elif ovr_resamp_algorithm is None:
        ovr_resamp_algorithm = 'CUBICSPLINE'

    gdal_ds.BuildOverviews(
        ovr_resamp_algorithm,
        overviews_list,
        gdal.TermProgress_nocb
    )

    del gdal_ds

    external_overview_file = filename + '.ovr'
    if os.path.isfile(external_overview_file):
        os.remove(external_overview_file)

    logger.info('        COG step 2: save as COG')

    temp_file = tempfile.NamedTemporaryFile(
        dir=scratch_dir,
        suffix='.tif',
        delete=False
    ).name

    tile_size = 512

    gdal_translate_options = [
        'BIGTIFF=IF_SAFER',
        'MAX_Z_ERROR=0',
        'TILED=YES',
        f'BLOCKXSIZE={tile_size}',
        f'BLOCKYSIZE={tile_size}',
        'COPY_SRC_OVERVIEWS=YES',
    ]

    if compression:
        gdal_translate_options.append(f'COMPRESS={compression}')

    if is_integer:
        gdal_translate_options.append('PREDICTOR=2')
    else:
        gdal_translate_options.append('PREDICTOR=3')

    # Do not apply NBITS to floating-point rasters.
    # NBITS=16 on Float32 can produce half-precision-like storage,
    # which causes platform-dependent float16/float32 read behavior.
    if is_integer:
        effective_nbits = _sanitize_nbits_for_dtype(gdal_dtype, nbits)

        if effective_nbits is not None:
            gdal_translate_options.append(f'NBITS={effective_nbits}')

            if logger is not None and effective_nbits != nbits:
                logger.info(
                    f'        Adjusted NBITS from {nbits} to {effective_nbits} '
                    f'for dtype {gdal.GetDataTypeName(gdal_dtype)}'
                )
    else:
        effective_nbits = None
        if nbits is not None and logger is not None:
            logger.info(
                f'        Ignoring NBITS={nbits} for floating-point dtype '
                f'{gdal.GetDataTypeName(gdal_dtype)}'
            )

    try:
        translate_kwargs = {
            "creationOptions": gdal_translate_options,
        }

        if not is_integer:
            translate_kwargs["outputType"] = gdal.GDT_Float32

        out_ds = gdal.Translate(
            temp_file,
            filename,
            **translate_kwargs
        )
        if out_ds is None:
            raise RuntimeError(f'gdal.Translate failed for {filename}')

        out_ds.FlushCache()
        out_ds = None

        shutil.move(temp_file, filename)

    except Exception:
        if os.path.exists(temp_file):
            os.remove(temp_file)
        raise


class _BlockSource:
    """
    Small helper to read either:
      - numpy array
      - raster path
      - gdal.Dataset
      - callable(xoff, yoff, xsize, ysize) -> np.ndarray
    """

    def __init__(self, source, name="source", shape=None):
        self.source = source
        self.name = name
        self._ds = None
        self._band = None
        self._shape = None

        if source is None:
            self._shape = shape

        elif isinstance(source, np.ndarray):
            self._shape = source.shape

        elif isinstance(source, str):
            self._ds = gdal.Open(source, gdal.GA_ReadOnly)
            if self._ds is None:
                raise RuntimeError(f"Could not open raster source: {source}")
            self._band = self._ds.GetRasterBand(1)
            self._shape = (self._ds.RasterYSize, self._ds.RasterXSize)

        elif isinstance(source, gdal.Dataset):
            self._ds = source
            self._band = self._ds.GetRasterBand(1)
            self._shape = (self._ds.RasterYSize, self._ds.RasterXSize)

        elif callable(source):
            if shape is None:
                raise ValueError(
                    f"shape must be provided when '{name}' is a callable"
                )
            self._shape = shape

        else:
            raise TypeError(
                f"Unsupported source type for '{name}': {type(source)}"
            )

    @property
    def shape(self):
        return self._shape

    def read(self, yoff, xoff, ysize, xsize):
        if self.source is None:
            return None

        if isinstance(self.source, np.ndarray):
            return self.source[yoff:yoff + ysize, xoff:xoff + xsize]

        if self._band is not None:
            return self._band.ReadAsArray(
                xoff=xoff,
                yoff=yoff,
                win_xsize=xsize,
                win_ysize=ysize,
            )

        if callable(self.source):
            return self.source(xoff, yoff, xsize, ysize)

        raise RuntimeError(f"Unexpected source state for '{self.name}'")

    def close(self):
        self._band = None
        self._ds = None


def _get_block_source_shape(block_source):
    """Return raster shape from simple or combined block source."""

    if block_source is None:
        return None

    if isinstance(block_source, np.ndarray):
        return list(block_source.shape)

    if isinstance(block_source, str):
        im_meta = get_meta_from_tif(block_source)
        return [im_meta['length'], im_meta['width']]

    if isinstance(block_source, dict):
        # Combined mask
        if block_source.get('combined', False):
            sources = block_source.get('sources', [])
            if len(sources) == 0:
                raise ValueError('Combined mask has no sources.')

            return _get_block_source_shape(sources[0])

        # Simple block source
        source = block_source.get('source', None)
        return _get_block_source_shape(source)

    raise TypeError(f'Unsupported block source type: {type(block_source)}')


def save_dswx_product_blockwise(
        wtr, output_file, geotransform,
        projection, scratch_dir='.',
        description=None, metadata=None,
        is_diag=False,
        is_wtr=False,
        is_conf=False,
        datatype='uint8',
        logger=None,
        lines_per_block=512,
        **dswx_processed_bands):
    """Save DSWx product using block-based processing.

    Parameters
    ----------
    wtr : dict, str, or numpy.ndarray
        Base image or block source.

        Recommended:
            _make_block_source(path, 'eq', 1)

        For DIAG:
            _make_block_source(path, 'scale_round_clip',
                               value=100, scale=100.0,
                               output_dtype=np.uint8)

    output_file : str
        Output GeoTIFF path.

    geotransform : tuple
        GDAL geotransform.

    projection : str
        GDAL projection.

    lines_per_block : int
        Number of lines to process per block.

    dswx_processed_bands : dict
        Optional masks. Each value may be a block source, combined mask,
        ndarray, raster path, or None.
    """

    msg = f'Saving dswx product blockwise: {output_file}'
    if logger is not None:
        logger.info(msg)
    else:
        print(msg)

    band_value_dict = band_assign_value_dict

    # Determine output shape
    data_shape = _get_block_source_shape(wtr)

    if data_shape is None:
        raise TypeError(
            'wtr must be a raster path, numpy array, simple block source, '
            'or combined block source.'
        )

    length, width = data_shape

    # Create output GeoTIFF
    gdal_type = np2gdal_conversion[str(datatype)]

    create_opts = [
        "TILED=YES",
        "BLOCKXSIZE=512",
        "BLOCKYSIZE=512",
        "COMPRESS=DEFLATE",
        "PREDICTOR=2",
        "ZLEVEL=6",
        "BIGTIFF=IF_SAFER",
    ]

    if datatype in ("uint8", "byte"):
        nbits = 8
        create_opts.append("NBITS=8")
    elif datatype in ("uint16",):
        nbits = 16
        create_opts.append("NBITS=16")
    else:
        nbits = None

    if not is_diag:
        create_opts.append("PHOTOMETRIC=PALETTE")

    driver = gdal.GetDriverByName("GTiff")
    gdal_ds = driver.Create(
        output_file,
        width,
        length,
        1,
        gdal_type,
        options=create_opts,
    )

    if gdal_ds is None:
        raise RuntimeError(f'Could not create output file: {output_file}')

    gdal_ds.SetGeoTransform(geotransform)
    gdal_ds.SetProjection(projection)

    gdal_band = gdal_ds.GetRasterBand(1)

    if not is_diag:
        if is_wtr:
            dswx_ctable = get_interpreted_dswx_ni_wtr_ctable()
        elif is_conf:
            dswx_ctable = get_interpreted_dswx_ni_conf_ctable()
        else:
            dswx_ctable = get_interpreted_dswx_s1_ctable()

        gdal_band.SetRasterColorTable(dswx_ctable)
        gdal_band.SetRasterColorInterpretation(gdal.GCI_PaletteIndex)

    gdal_band.SetNoDataValue(band_value_dict['no_data'])

    if metadata is not None:
        gdal_band.SetMetadata(metadata)

    if description is not None:
        gdal_band.SetDescription(description)

    # Determine band priority
    # Same as previous logic: inundated vegetation applied last.
    dswx_processed_bands_keys = dswx_processed_bands.keys()

    sorted_band_keys = sorted(
        band_value_dict.keys(),
        key=lambda x: x.lower() == 'inundated_vegetation'
    )

    active_band_keys = []

    for band_key in sorted_band_keys:
        key = band_key.lower()

        if key not in dswx_processed_bands_keys:
            continue

        mask_source = dswx_processed_bands.get(key, None)

        if mask_source is None:
            if logger is not None:
                logger.debug(f"    {key} mask is None; skipping")
            continue

        active_band_keys.append(band_key)

        msg = f'    {key} found {band_value_dict[band_key]}'
        if logger is not None:
            logger.info(msg)
        else:
            print(msg)

    # Block processing
    pad_shape = (0, 0)
    block_params = block_param_generator(
        lines_per_block,
        data_shape,
        pad_shape,
    )

    out_dtype = np.dtype(datatype)

    for block_ind, block_param in enumerate(block_params):
        if logger is not None:
            logger.info(f'save DSWx product block {block_ind}')

        # Base WTR/output block
        if isinstance(wtr, dict) and wtr.get('combined', False):
            out_block = _evaluate_mask(wtr, block_param)
        elif isinstance(wtr, dict):
            out_block = _evaluate_block_source(wtr, block_param)
        else:
            out_block = _read_block(wtr, block_param)

        if out_block is None:
            raise ValueError('Base wtr block is None.')

        out_block = np.asarray(out_block).astype(out_dtype, copy=True)

        # Apply each DSWx class mask
        for band_key in active_band_keys:
            key = band_key.lower()
            mask_source = dswx_processed_bands[key]

            mask_block = _evaluate_mask(mask_source, block_param)

            if mask_block is None:
                continue

            if mask_block.dtype != np.bool_:
                mask_block = mask_block.astype(np.bool_, copy=False)

            if mask_block.shape != out_block.shape:
                raise ValueError(
                    f"Mask '{key}' block shape {mask_block.shape} "
                    f"!= output block shape {out_block.shape}"
                )

            np.putmask(
                out_block,
                mask_block,
                band_value_dict[band_key]
            )

        # Write block
        gdal_band.WriteArray(
            out_block,
            xoff=0,
            yoff=block_param.write_start_line,
        )

    # Close and COG
    gdal_band.FlushCache()
    gdal_band = None

    gdal_ds.FlushCache()
    gdal_ds = None

    if nbits is None:
        _save_as_cog(output_file, scratch_dir)
    else:
        _save_as_cog(output_file, scratch_dir, nbits=nbits)


def _read_block(path_or_array, block_param):
    """
    Read one block from either a raster path or an in-memory array.

    Prefer raster path for low memory.
    Array support is kept for compatibility.
    """
    if path_or_array is None:
        return None

    if isinstance(path_or_array, str):
        return get_raster_block(path_or_array, block_param)

    if isinstance(path_or_array, np.ndarray):
        y0 = block_param.read_start_line
        y1 = block_param.read_start_line + block_param.read_length
        x0 = 0
        x1 = -1
        return path_or_array[y0:y1, x0:x1]

    raise TypeError(f'Unsupported block source type: {type(path_or_array)}')


def _apply_mask_operation(block, operation=None, value=None, scale=None,
                          output_dtype=None):
    """
    Convert a raster block into a mask or scaled data block.
    """
    if operation is None:
        out = block

    elif operation == 'eq':
        out = block == value

    elif operation == 'ne':
        out = block != value

    elif operation == 'gt':
        out = block > value

    elif operation == 'ge':
        out = block >= value

    elif operation == 'lt':
        out = block < value

    elif operation == 'le':
        out = block <= value

    elif operation == 'scale_round_clip':
        out = np.clip(np.rint(block * scale), 0, value)

    else:
        raise ValueError(f'Unsupported operation: {operation}')

    if output_dtype is not None:
        out = out.astype(output_dtype, copy=False)

    return out


def _make_block_source(source, operation=None, value=None,
                       scale=None, output_dtype=None):
    """
    Return a lightweight dict describing how to read/process each block.

    Examples
    --------
    _make_block_source(path, 'eq', 1)
    _make_block_source(path, 'gt', 0)
    _make_block_source(path, 'scale_round_clip', 100, scale=100.0,
                       output_dtype=np.uint8)
    """
    return {
        'source': source,
        'operation': operation,
        'value': value,
        'scale': scale,
        'output_dtype': output_dtype,
    }


def _evaluate_block_source(block_source, block_param):
    """
    Read and process one block from a block source definition.
    """
    if block_source is None:
        return None

    block = _read_block(block_source['source'], block_param)

    return _apply_mask_operation(
        block,
        operation=block_source.get('operation'),
        value=block_source.get('value'),
        scale=block_source.get('scale'),
        output_dtype=block_source.get('output_dtype'),
    )


def _combine_block_masks(block_param, op, *mask_sources):
    """
    Combine multiple block masks.

    This supports nested combined masks, e.g.

        combined(and,
            combined(and, landcover_is_0, water_is_1),
            wetland
        )

    Parameters
    ----------
    block_param : object
        Block parameter from block_param_generator.

    op : str
        'or', 'and', or 'and_not'.

    mask_sources : tuple
        Simple block sources or combined mask sources.

    Returns
    -------
    numpy.ndarray or None
        Boolean mask block.
    """
    masks = []

    for mask_source in mask_sources:
        if mask_source is None:
            continue

        # IMPORTANT:
        # Use _evaluate_mask(), not _evaluate_block_source(),
        # because mask_source may itself be a combined mask.
        mask = _evaluate_mask(mask_source, block_param)

        if mask is None:
            continue

        masks.append(mask.astype(bool, copy=False))

    if not masks:
        return None

    out = masks[0]

    if op == 'or':
        for mask in masks[1:]:
            out = out | mask

    elif op == 'and':
        for mask in masks[1:]:
            out = out & mask

    elif op == 'and_not':
        if len(masks) != 2:
            raise ValueError(
                "'and_not' operation expects exactly two valid masks."
            )
        out = masks[0] & (~masks[1])

    else:
        raise ValueError(f'Unsupported combine operation: {op}')

    return out


def _make_combined_mask(op, *mask_sources):
    """
    Return a combined mask definition.
    """
    return {
        'combined': True,
        'op': op,
        'sources': mask_sources,
    }


def _evaluate_mask(mask_source, block_param):
    """
    Evaluate either a simple block source or a combined mask source.
    """
    if mask_source is None:
        return None

    if isinstance(mask_source, dict) and mask_source.get('combined', False):
        return _combine_block_masks(
            block_param,
            mask_source['op'],
            *mask_source['sources']
        )

    if isinstance(mask_source, dict):
        return _evaluate_block_source(mask_source, block_param)

    # Optional compatibility:
    # allow direct raster paths or numpy arrays as masks.
    block = _read_block(mask_source, block_param)

    if block is None:
        return None

    return block.astype(bool, copy=False)


def _count_raster_value_blockwise(
        raster_path,
        target_value,
        lines_per_block=512):
    """Count pixels equal to target_value using block processing."""

    im_meta = get_meta_from_tif(raster_path)

    data_shape = [
        im_meta['length'],
        im_meta['width']
    ]

    pad_shape = (0, 0)

    block_params = block_param_generator(
        lines_per_block,
        data_shape,
        pad_shape
    )

    count = 0

    for block_param in block_params:
        block = get_raster_block(
            raster_path,
            block_param
        )

        count += np.count_nonzero(block == target_value)

    return count


def convert_rounded_coordinates(
        corners,
        from_epsg, to_epsg,
        x_snap=30, y_snap=30):
    """
    Transform and round coordinates from one EPSG coordinate system to another.

    Parameters
    ----------
    corners : list of tuples
        A list of coordinate pairs (x, y) in the source coordinate reference
        system (CRS).
    from_epsg : int
        The EPSG code of the source CRS.
    to_epsg : int
        The EPSG code of the destination CRS.
    x_snap : int, optional
        The grid size in the x-direction to which transformed x-coordinates
        will be rounded. Default is 30.
    y_snap : int, optional
        The grid size in the y-direction to which transformed y-coordinates
        will be rounded. Default is 30.

    Returns
    -------
    transformed_coords : list of tuples
        A list of transformed and rounded coordinate pairs (x, y) in the
        destination CRS.

    Notes
    -----
    This function converts a list of coordinates from one EPSG coordinate
    system to another and then rounds the transformed coordinates to the
    nearest multiples of specified grid sizes (x_snap and y_snap). This is
    useful for aligning coordinates to a regular grid in the destination CRS.
    """
    transformer = Transformer.from_crs(f"epsg:{from_epsg}", f"epsg:{to_epsg}",
                                       always_xy=True)

    rounded_coords = []
    for corner in corners:
        x, y = transformer.transform(corner[0], corner[1])
        rounded_coords.append((np.round(x / x_snap) * x_snap,
                               np.round(y / y_snap) * y_snap))

    return rounded_coords


def change_epsg_tif(input_tif, output_tif, epsg_output,
                    resample_method='nearest',
                    output_nodata='NaN'):
    """Resample the input geotiff image to new EPSG code.

    Parameters
    ----------
    input_tif: str
        geotiff file path to be changed
    output_tif: str
        geotiff file path to be saved
    epsg_output: int
        new EPSG code
    """
    metadata = get_meta_from_tif(input_tif)

    # Get coordinates of the upper left corner
    x_min = metadata['geotransform'][0]
    y_max = metadata['geotransform'][3]

    # Get pixel dimensions
    pixel_x_spacing = metadata['geotransform'][1]
    pixel_y_spacing = metadata['geotransform'][5]

    # Get the number of rows and columns
    cols = metadata['width']
    rows = metadata['length']

    # Calculate coordinates of the lower right corner
    x_max = x_min + (cols * pixel_x_spacing)
    y_min = y_max + (rows * pixel_y_spacing)

    corners = [
        (x_min, y_max),  # Top-left
        (x_max, y_max),  # Top-right
        (x_min, y_min),  # Bottom-left
        (x_max, y_min)  # Bottom-right
    ]

    corner_output = convert_rounded_coordinates(
        corners,
        metadata['epsg'],
        epsg_output,
        x_snap=pixel_x_spacing,
        y_snap=pixel_y_spacing)

    x_coords, y_coords = zip(*corner_output)
    x_min_output, x_max_output = min(x_coords), max(x_coords)
    y_min_output, y_max_output = min(y_coords), max(y_coords)

    opt = gdal.WarpOptions(
        dstSRS=f'EPSG:{epsg_output}',
        resampleAlg=resample_method,
        outputBounds=[
            x_min_output,
            y_min_output,
            x_max_output,
            y_max_output],
        dstNodata=output_nodata,
        xRes=metadata['geotransform'][1],
        yRes=metadata['geotransform'][5],
        format='GTIFF',
        creationOptions=['COMPRESS=DEFLATE',
                         'PREDICTOR=2'])

    gdal.Warp(output_tif, input_tif, options=opt)


def get_invalid_area(geotiff_path,
                     output_path=None,
                     scratch_dir=None,
                     lines_per_block=None):
    """get invalid areas (NaN) from GeoTiff and save it
    to new GeoTiff

    Parameters
    ----------
    geotiff_path: str
        full path for filename to get invalid area
    output_file: str
        full path for filename to save invalid area
    scratch_dir: str
        temporary file path to process COG file.
    """
    im_meta = get_meta_from_tif(geotiff_path)

    pad_shape = (0, 0)
    block_params = block_param_generator(
        lines_per_block=lines_per_block,
        data_shape=(im_meta['length'],
                    im_meta['width']),
        pad_shape=pad_shape)

    for block_param in block_params:
        image = get_raster_block(
            geotiff_path,
            block_param)

        if image.ndim == 3:
            no_data_raster = np.isnan(
                np.squeeze(image[0, :, :]))
        else:
            no_data_raster = np.isnan(image)

        write_raster_block(
            out_raster=output_path,
            data=no_data_raster,
            block_param=block_param,
            geotransform=im_meta['geotransform'],
            projection=im_meta['projection'],
            datatype='byte')

    if scratch_dir is not None:
        _save_as_cog(output_path, scratch_dir)


def get_meta_from_tif(tif_file_name):
    """Read metadata from geotiff

    Parameters
    ----------
    input_tif_str: str
        geotiff file path to read the band

    Returns
    -------
    meta_dict: dict
        dictionary containing geotransform, projection, image size,
        utmzone, and epsg code.
    """
    if type(tif_file_name) is list:
        tif_name = tif_file_name[0]
    else:
        tif_name = tif_file_name
    tif_gdal = gdal.Open(tif_name)
    meta_dict = {}
    meta_dict['band_number'] = tif_gdal.RasterCount
    meta_dict['geotransform'] = tif_gdal.GetGeoTransform()
    meta_dict['projection'] = tif_gdal.GetProjection()
    meta_dict['length'] = tif_gdal.RasterYSize
    meta_dict['width'] = tif_gdal.RasterXSize
    proj = osr.SpatialReference(wkt=meta_dict['projection'])
    meta_dict['utmzone'] = proj.GetUTMZone()
    output_epsg = proj.GetAttrValue('AUTHORITY', 1)
    meta_dict['epsg'] = output_epsg
    tif_gdal = None

    return meta_dict


def _get_tile_srs_bbox(tile_min_y_utm, tile_max_y_utm,
                       tile_min_x_utm, tile_max_x_utm,
                       tile_srs, polygon_srs):
    """Get tile bounding box for a given spatial reference system (SRS)

       Parameters
       ----------
       tile_min_y_utm: float
              Tile minimum Y-coordinate (UTM)
       tile_max_y_utm: float
              Tile maximum Y-coordinate (UTM)
       tile_min_x_utm: float
              Tile minimum X-coordinate (UTM)
       tile_max_x_utm: float
              Tile maximum X-coordinate (UTM)
       tile_srs: osr.SpatialReference
              Tile original spatial reference system (SRS)
       polygon_srs: osr.SpatialReference
              Polygon spatial reference system (SRS). If the polygon
              SRS is geographic, its Axis Mapping Strategy will
              be updated to osr.OAMS_TRADITIONAL_GIS_ORDER
       Returns
       -------
       tile_polygon: ogr.Geometry
              Rectangle representing polygon SRS bounding box
       tile_min_y: float
              Tile minimum Y-coordinate (polygon SRS)
       tile_max_y: float
              Tile maximum Y-coordinate (polygon SRS)
       tile_min_x: float
              Tile minimum X-coordinate (polygon SRS)
       tile_max_x: float
              Tile maximum X-coordinate (polygon SRS)
    """

    # forces returned values from TransformPoint() to be (x, y, z)
    # rather than (y, x, z) for geographic SRS
    if polygon_srs.IsGeographic():
        try:
            polygon_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        except AttributeError:
            logger.warning('WARNING Could not set the ancillary input SRS axis'
                           ' mapping strategy (SetAxisMappingStrategy())'
                           ' to osr.OAMS_TRADITIONAL_GIS_ORDER')
    transformation = osr.CoordinateTransformation(tile_srs, polygon_srs)

    elevation = 0
    tile_x_array = np.zeros((4))
    tile_y_array = np.zeros((4))
    tile_x_array[0], tile_y_array[0], z = transformation.TransformPoint(
        tile_min_x_utm, tile_max_y_utm, elevation)
    tile_x_array[1], tile_y_array[1], z = transformation.TransformPoint(
        tile_max_x_utm, tile_max_y_utm, elevation)
    tile_x_array[2], tile_y_array[2], z = transformation.TransformPoint(
        tile_max_x_utm, tile_min_y_utm, elevation)
    tile_x_array[3], tile_y_array[3], z = transformation.TransformPoint(
        tile_min_x_utm, tile_min_y_utm, elevation)
    tile_min_y = np.min(tile_y_array)
    tile_max_y = np.max(tile_y_array)
    tile_min_x = np.min(tile_x_array)
    tile_max_x = np.max(tile_x_array)

    # handles antimeridian: tile_max_x around +180 and tile_min_x around -180
    # add 360 to tile_min_x, so it becomes a little greater than +180
    if tile_max_x > tile_min_x + 340:
        tile_min_x, tile_max_x = tile_max_x, tile_min_x + 360

    tile_ring = ogr.Geometry(ogr.wkbLinearRing)
    tile_ring.AddPoint(tile_min_x, tile_max_y)
    tile_ring.AddPoint(tile_max_x, tile_max_y)
    tile_ring.AddPoint(tile_max_x, tile_min_y)
    tile_ring.AddPoint(tile_min_x, tile_min_y)
    tile_ring.AddPoint(tile_min_x, tile_max_y)
    tile_polygon = ogr.Geometry(ogr.wkbPolygon)
    tile_polygon.AddGeometry(tile_ring)
    tile_polygon.AssignSpatialReference(polygon_srs)
    return tile_polygon, tile_min_y, tile_max_y, tile_min_x, tile_max_x


def _create_ocean_mask(shapefile, margin_km, scratch_dir,
                       geotransform, projection, length, width,
                       polygon_water,
                       temp_files_list=None
                       ):
    """Compute ocean mask from NOAA GSHHS shapefile.

       Parameters
       ----------
       shapefile: str
              NOAA GSHHS shapefile (e.g., 'GSHHS_f_L1.shp')
       margin_km: int
              Margin (buffer) towards the ocean to be added to the shore lines
              in km
       scratch_dir: str
              Directory for temporary files
       geotransform: numpy.ndarray
              Geotransform describing the DSWx-HLS product geolocation
       projection: str
              DSWx-HLS product's projection
       length: int
              DSWx-HLS product's length (number of lines)
       width: int
              DSWx-HLS product's width (number of columns)
       temp_files_list: list (optional)
              Mutable list of temporary files. If provided,
              paths to the temporary files generated will be
              appended to this list.

       Returns
       -------
       ocean_mask : numpy.ndarray
              Ocean mask (0: land, 1: ocean)
    """
    logger.info('creating the ocean mask')

    tile_min_x_utm, tile_dx_utm, _, tile_max_y_utm, _, tile_dy_utm = \
        geotransform
    tile_max_x_utm = tile_min_x_utm + width * tile_dx_utm
    tile_min_y_utm = tile_max_y_utm + length * tile_dy_utm

    tile_srs = osr.SpatialReference()
    tile_srs.ImportFromProj4(projection)

    # convert margin from km to meters
    margin_m = int(1000 * margin_km)

    tile_polygon = None
    ocean_mask = np.zeros((length, width), dtype=np.uint8)
    shapefile_ds = ogr.Open(shapefile, 0)

    for layer in shapefile_ds:
        for feature in layer:
            geom = feature.GetGeometryRef()
            if geom.GetGeometryName() != 'POLYGON' and \
               geom.GetGeometryName() != 'MULTIPOLYGON':
                continue

            if tile_polygon is None:
                polygon_srs = geom.GetSpatialReference()
                tile_polygon_with_margin, *_ = \
                    _get_tile_srs_bbox(tile_min_y_utm - 2 * margin_m,
                                       tile_max_y_utm + 2 * margin_m,
                                       tile_min_x_utm - 2 * margin_m,
                                       tile_max_x_utm + 2 * margin_m,
                                       tile_srs, polygon_srs)

            # test if current geometry intersects with the tile
            if not geom.Intersects(tile_polygon_with_margin):
                continue

            # intersect shoreline polygon to the tile and update its
            # spatial reference system (SRS) to match the tile SRS
            intersection_polygon = geom.Intersection(tile_polygon_with_margin)
            intersection_polygon.AssignSpatialReference(polygon_srs)
            intersection_polygon.TransformTo(tile_srs)

            # add margin to polygon
            if polygon_water:
                margin_m = -1 * margin_m

            intersection_polygon = intersection_polygon.Buffer(margin_m)

            # Update feature with intersected polygon
            feature.SetGeometry(intersection_polygon)

            # Set up the shapefile driver
            shapefile_driver = ogr.GetDriverByName("ESRI Shapefile")

            temp_shapefile_filename = tempfile.NamedTemporaryFile(
                dir=scratch_dir, suffix='.shp').name

            out_ds = shapefile_driver.CreateDataSource(temp_shapefile_filename)
            out_layer = out_ds.CreateLayer("polygon", tile_srs, ogr.wkbPolygon)
            out_layer.CreateFeature(feature)

            gdal_ds = \
                gdal.GetDriverByName('MEM').Create('',
                                                   width,
                                                   length,
                                                   gdal.GDT_Byte)
            gdal_ds.SetGeoTransform(geotransform)
            gdal_ds.SetProjection(projection)
            gdal.RasterizeLayer(gdal_ds, [1], out_layer, burn_values=[1])
            current_ocean_mask = gdal_ds.ReadAsArray()
            gdal_ds = None

            if temp_files_list is not None:
                for extension in ['.shp', '.prj', '.dbf', '.shx']:
                    temp_file = temp_shapefile_filename.replace(
                        '.shp', extension)
                    if not os.path.isfile(temp_file):
                        continue
                    temp_files_list.append(temp_file)

            ocean_mask |= current_ocean_mask

    # if polygon represent the land, then create inverse binary.
    if not polygon_water:
        ocean_mask = ocean_mask == 0
    return ocean_mask


def create_geotiff_with_one_value(outpath, shape, filled_value):
    """
    Create a new GeoTIFF file filled with a specified value.

    Parameters
    ----------
    outpath: str
        The file path where the new GeoTIFF will be saved.
    shape: tuple
        A tuple (height, width) representing the dimensions of the GeoTIFF.
    filled_value: float
        The value with which the GeoTIFF will be filled.
    """
    # Set up the new file's spatial properties
    height, width = shape

    # Create the file with a single band, Float32 type
    driver = gdal.GetDriverByName("GTiff")
    ds = driver.Create(outpath, width, height, 1, gdal.GDT_Float32)

    # Write zeros to the raster band
    band = ds.GetRasterBand(1)
    band.WriteArray(np.full((height, width), filled_value, dtype=np.float32))
    band.FlushCache()

    ds = None  # Close the file


def get_raster_block(raster_path, block_param):
    ''' Get a block of data from raster.
        Raster can be a HDF5 file or a GDAL-friendly raster

    Parameters
    ----------
    raster_path: str
        raster path where a block is to be read from. String value represents a
        filepath for GDAL rasters.
    block_param: BlockParam
        Object specifying size of block and where to read from raster,
        and amount of padding for the read array

    Returns
    -------
    data_block: np.ndarray
        Block read from raster with shape specified in block_param.
    '''
    # Open input data using GDAL to get raster length
    ds_data = gdal.Open(raster_path, gdal.GA_ReadOnly)

    # Number of bands in the raster
    num_bands = ds_data.RasterCount
    # List to store blocks from each band
    data_blocks = []
    for i in range(num_bands):
        band = ds_data.GetRasterBand(i+1)
        data_block = band.ReadAsArray(
            0,
            block_param.read_start_line,
            block_param.data_width,
            block_param.read_length)

        if data_block is None:
            raise RuntimeError(f"ReadAsArray returned None for {raster_path=}, "
                            f"{block_param.read_start_line=}, {block_param.data_width=}, {block_param.read_length=}")

        try:
            shp = data_block.shape
            ndim = data_block.ndim
        except Exception:
            raise RuntimeError(f"Unexpected ReadAsArray return type: {type(data_block)}")

        if ndim == 0:
            raise RuntimeError(
                f"ReadAsArray returned 0-D array for {raster_path=}, band={i+1}, "
                f"{block_param.read_start_line=}, {block_param.data_width=}, {block_param.read_length=}, "
                f"{block_param.block_pad=}. shape={shp}"
            )

        # Pad data_block with zeros according to pad_length/pad_width
        data_block = np.pad(data_block, block_param.block_pad,
                            mode='constant', constant_values=0)

        if data_block.ndim == 1:
            data_block = data_block[np.newaxis, :]
        data_blocks.append(data_block)
    data_blocks = np.array(data_blocks)

    if num_bands == 1:
        data_blocks = np.reshape(data_blocks,
                                 [data_blocks.shape[1],
                                  data_blocks.shape[2]])
    return data_blocks


def write_raster_block(out_raster, data,
                       block_param, geotransform, projection,
                       datatype='byte',
                       cog_flag=False,
                       scratch_dir='.'):
    """
    Write processed data block to the specified raster file.

    Parameters
    ----------
    out_raster : h5py.Dataset or str
        Raster where data needs to be written. String value represents
        filepath for GDAL rasters.
    data : np.ndarray
        Data to be written to the raster.
    block_param : BlockParam
        Specifications for the data block to be written.
    geotransform : tuple
        GeoTransform parameters for the raster.
    projection : str
        Projection string for the raster.
    datatype : str, optional
        Data type of the raster. Defaults to 'byte'.
    cog_flag : bool, optional
        If True, converts the raster to COG format. Defaults to False.
    scratch_dir : str, optional
        Directory for intermediate processing. Defaults to '.'.
    """
    gdal_type = np2gdal_conversion[datatype]

    data = np.array(data, dtype=datatype)
    ndim = data.ndim
    number_band = 1 if ndim < 3 else data.shape[0]

    data_start_without_pad = block_param.write_start_line - \
        block_param.read_start_line + block_param.block_pad[0][0]
    data_end_without_pad = data_start_without_pad + \
        block_param.block_length

    if block_param.write_start_line == 0:
        driver = gdal.GetDriverByName('GTiff')
        ds_data = driver.Create(out_raster,
                                block_param.data_width,
                                block_param.data_length,
                                number_band, gdal_type)
        if not ds_data:
            raise IOError(f"Failed to create raster: {out_raster}")

        ds_data.SetGeoTransform(geotransform)
        ds_data.SetProjection(projection)
    else:
        ds_data = gdal.Open(out_raster, gdal.GA_Update)
        if not ds_data:
            raise IOError(f"Failed to open raster for update: {out_raster}")

    if ndim == 3:
        for im_ind in range(0, number_band):

            ds_data.GetRasterBand(im_ind+1).WriteArray(
                data[im_ind,
                     data_start_without_pad:data_end_without_pad,
                     :],
                xoff=0,
                yoff=block_param.write_start_line)
    elif data.ndim == 2:
        data_towrite = data[data_start_without_pad:data_end_without_pad, :]
        ds_data.GetRasterBand(1).WriteArray(
            data_towrite,
            xoff=0,
            yoff=block_param.write_start_line)
    # data.ndim == 1
    else:
        ds_data.GetRasterBand(1).WriteArray(
            np.reshape(data, [1, len(data)]),
            xoff=0,
            yoff=block_param.write_start_line)
    del ds_data

    # Write COG is cog_flag is True and last block.
    if (block_param.write_start_line + block_param.block_length ==
    block_param.data_length) and cog_flag:

        if datatype in ['float32', 'float64', 'float']:
            _save_as_cog(out_raster, scratch_dir, nbits=None)
        else:
            _save_as_cog(out_raster, scratch_dir)

def block_param_generator(lines_per_block, data_shape, pad_shape):
    ''' Generator for block specific parameter class.

    Parameters
    ----------
    lines_per_block: int
        Lines to be processed per block (in batch).
    data_shape: tuple(int, int)
        Length and width of input raster.
    pad_shape: tuple(int, int)
        Padding for the length and width of block to be filtered.

    Returns
    -------
    _: BlockParam
        BlockParam object for current block
    '''
    data_length, data_width = data_shape
    pad_length, pad_width = pad_shape
    half_pad_length = pad_length // 2
    half_pad_width = pad_width // 2

    # Calculate number of blocks to break raster into
    num_blocks = int(np.ceil(data_length / lines_per_block))

    for block in range(num_blocks):
        start_line = block * lines_per_block

        # Discriminate between first, last, and middle blocks
        first_block = block == 0
        last_block = block == num_blocks - 1 or num_blocks == 1
        middle_block = not first_block and not last_block

        # Determine block size; Last block uses leftover lines
        block_length = data_length - start_line \
            if last_block else lines_per_block
        # Determine padding along length. Full padding for middle blocks
        # Half padding for start and end blocks
        read_length_pad = pad_length if middle_block else half_pad_length

        # Determine 1st line of output
        write_start_line = block * lines_per_block

        # Determine 1st dataset line to read. Subtract half padding length
        # to account for additional lines to be read.
        read_start_line = block * lines_per_block - half_pad_length

        # If applicable, save negative start line as deficit
        # to account for later
        read_start_line, start_line_deficit = (
            0, read_start_line) if read_start_line < 0 else (
            read_start_line, 0)

        # Initial guess at number lines to read; accounting
        # for negative start at the end
        read_length = block_length + read_length_pad
        if not first_block:
            read_length -= abs(start_line_deficit)

        # Check for over-reading and adjust lines read as needed
        end_line_deficit = min(
            data_length - read_start_line - read_length, 0)
        read_length -= abs(end_line_deficit)

        # Determine block padding in length
        if first_block:
            # Only the top part of the block should be padded.
            # If end_deficit_line=0 we have a sufficient number
            # of lines to be read in the subsequent block
            top_pad = half_pad_length
            bottom_pad = abs(end_line_deficit)
        elif last_block:
            # Only the bottom part of the block should be padded
            top_pad = abs(
                start_line_deficit) if start_line_deficit < 0 else 0
            bottom_pad = half_pad_length
        else:
            # Top and bottom should be added taking into account line deficit
            top_pad = abs(
                start_line_deficit) if start_line_deficit < 0 else 0
            bottom_pad = abs(end_line_deficit)

        block_pad = ((top_pad, bottom_pad),
                     (half_pad_width, half_pad_width))

        yield BlockParam(block_length,
                         write_start_line,
                         read_start_line,
                         read_length,
                         block_pad,
                         data_width,
                         data_length)

    return


@dataclass
class BlockParam:
    '''
    Class for block specific parameters
    Facilitate block parameters exchange between functions
    '''
    # Length of current block to filter; padding not included
    block_length: int

    # First line to write to for current block
    write_start_line: int

    # First line to read from dataset for current block
    read_start_line: int

    # Number of lines to read from dataset for current block
    read_length: int

    # Padding to be applied to read in current block. First tuple is padding to
    # be applied to top/bottom (along length). Second tuple is padding to be
    # applied to left/right (along width). Values in second tuple do not change
    # included in class so one less value is passed between functions.
    block_pad: tuple

    # Width of current block. Value does not change per block; included to
    # in class so one less value is to be passed between functions.
    data_width: int

    data_length: int


def merge_binary_layers(layer_list, value_list, merged_layer_path,
                        lines_per_block, mode='or', cog_flag=True,
                        scratch_dir='.'):
    """
    Merges multiple raster layers into a single binary layer based on specified
    values and a logical operation ('and' or 'or').

    Parameters
    ----------
    layer_list : list of str
        List of paths to the raster files (layers) to be merged.
    value_list : list
        List of values corresponding to each raster file. A pixel in the
        output binary layer is set if it matches the value in the respective
        input layer.
    merged_layer_path : str
        Path to save the merged binary layer.
    lines_per_block : int
        Number of lines per block for processing the data in chunks.
    mode : str, optional
        Logical operation to apply for merging ('and' or 'or').
        The default is 'or'.
    cog_flag : bool, optional
        Write to COG if True. Defaults to True.
    scratch_dir : str, optional
        Path to scratch dir. Defaults to '.'.

    Returns
    -------
    None
        The function saves the merged binary layer at `merged_layer_path`.
    """

    if len(layer_list) != len(value_list):
        raise ValueError(
            'Number of layers does not match with number of values')

    # Getting metadata from the reference layer
    meta_info = get_meta_from_tif(layer_list[0])
    data_shape = [meta_info['length'], meta_info['width']]

    # Setting padding for block processing
    pad_shape = (0, 0)
    block_params = block_param_generator(
        lines_per_block, data_shape, pad_shape)

    # Determine the logical operation function
    logical_function = np.logical_or if mode == 'or' else np.logical_and

    # Iterating through blocks
    for block_param in block_params:
        combined_binary_image = None

        for layer, value in zip(layer_list, value_list):
            layer_block = get_raster_block(layer, block_param)
            binary_image = (layer_block == value).astype(np.uint8)

            if combined_binary_image is None:
                combined_binary_image = binary_image
            else:
                combined_binary_image = logical_function(
                    combined_binary_image, binary_image).astype(np.uint8)

        # Writing the merged block to the output raster
        write_raster_block(
            out_raster=merged_layer_path,
            data=combined_binary_image,
            block_param=block_param,
            geotransform=meta_info['geotransform'],
            projection=meta_info['projection'],
            datatype='byte',
            cog_flag=cog_flag,
            scratch_dir=scratch_dir)


def merge_binary_layers_fast(
    layer_list,
    value_list,
    merged_layer_path,
    lines_per_block,
    mode="or",
    cog_flag=False,          # IMPORTANT: do not COG per block
    scratch_dir=".",
    out_blockx=512,
    out_blocky=512,
):
    if len(layer_list) != len(value_list):
        raise ValueError("Number of layers does not match number of values")

    meta_info = get_meta_from_tif(layer_list[0])
    ysize = meta_info["length"]
    xsize = meta_info["width"]

    # open all inputs once
    in_ds = []
    in_band = []
    for p in layer_list:
        ds = gdal.Open(p, gdal.GA_ReadOnly)
        if ds is None:
            raise RuntimeError(f"Failed to open: {p}")
        if ds.RasterXSize != xsize or ds.RasterYSize != ysize:
            raise ValueError(f"Size mismatch for {p}")
        in_ds.append(ds)
        in_band.append(ds.GetRasterBand(1))

    # create output once
    driver = gdal.GetDriverByName("GTiff")
    create_opts = [
        "TILED=YES",
        f"BLOCKXSIZE={out_blockx}",
        f"BLOCKYSIZE={out_blocky}",
        "COMPRESS=DEFLATE",
        "PREDICTOR=2",
        "ZLEVEL=6",
        "BIGTIFF=IF_SAFER",
        "NBITS=8",
    ]
    out_ds = driver.Create(merged_layer_path, xsize, ysize, 1, gdal.GDT_Byte, options=create_opts)
    if out_ds is None:
        raise RuntimeError(f"Failed to create output: {merged_layer_path}")
    out_ds.SetGeoTransform(meta_info["geotransform"])
    out_ds.SetProjection(meta_info["projection"])
    out_band = out_ds.GetRasterBand(1)
    out_band.SetNoDataValue(0)

    # block loop (full width strips, matching your current approach)
    for yoff in range(0, ysize, lines_per_block):
        ywin = min(lines_per_block, ysize - yoff)
        xoff = 0
        xwin = xsize

        combined = None  # bool
        for b, val in zip(in_band, value_list):
            arr = b.ReadAsArray(xoff, yoff, xwin, ywin)
            m = (arr == val)  # bool

            if combined is None:
                combined = m
            else:
                if mode == "or":
                    np.logical_or(combined, m, out=combined)
                elif mode == "and":
                    np.logical_and(combined, m, out=combined)
                else:
                    raise ValueError("mode must be 'or' or 'and'")

        out_band.WriteArray(combined.astype(np.uint8, copy=False), xoff, yoff)

    out_band.FlushCache()
    out_ds.FlushCache()

    # close all
    out_band = None
    out_ds = None
    for ds in in_ds:
        ds = None

    # optional: do ONE COG conversion at the end
    if cog_flag:
        _save_as_cog(merged_layer_path, scratch_dir, nbits=8)

def intensity_display(intensity, outputdir, pol, immin=-30, immax=0):
    """save intensity images into png file

    Parameters
    ----------
    intensity: numpy.ndarray
        2 dimensional array containing linear intensity
    outputdir: str
        path for output directory
    pol: str
        specific polarization added to the file name
    immin: float
        minimum dB value for displaying intensity
    immax: float
        maximum dB value for displaying intensity
    """
    plt.figure(figsize=(20, 20))
    _, ax = plt.subplots(1, 1, figsize=(15, 15))
    ax.imshow(10 * np.log10(intensity),
              cmap=plt.get_cmap('gray'),
              vmin=immin,
              vmax=immax)
    plt.title('RTC')
    plt.savefig(os.path.join(outputdir, f'RTC_intensity_{pol}'))


def block_threshold_visualization(intensity, block_row, block_col,
                                  threshold_tile, output_dir, fig_name):
    """
    Visualize an intensity image overlaid with threshold values from
    specified blocks/subtiles.

    Parameters
    ----------
    intensity : numpy.ndarray
        A 2D or 3D array representing the intensity of the image.
        If 3D, only the second and third dimensions (rows and columns)
        are used for visualization.
    block_row : int
        Number of rows in each block/subtile.
    block_col : int
        Number of columns in each block/subtile.
    threshold_tile : numpy.ndarray
        2D array containing the threshold values for each block/subtile.
        Its dimensions should match the number of blocks in the intensity
        image.
    outputdir : str
        Path to the directory where visualizations will be saved.
    figname : str
        Name for the saved visualization figure.
    """

    if intensity.ndim == 2:
        rows, cols = intensity.shape
    elif intensity.ndim == 3:
        _, rows, cols = intensity.shape

    nrow_tile = int(np.ceil(rows / block_row))
    ncol_tile = int(np.ceil(cols / block_col))
    assert nrow_tile == threshold_tile.shape[0], 'Row tile size error'
    assert ncol_tile == threshold_tile.shape[1], 'Column tile size error'

    intensity_db = 10 * np.log10(intensity)

    plt.figure(figsize=(20, 20))
    vmin, vmax = np.nanpercentile(intensity_db, [5, 95])
    plt.imshow(intensity_db, cmap='gray', vmin=vmin, vmax=vmax)

    threshold_oversample = np.zeros_like(intensity_db)
    for i in range(nrow_tile):
        for j in range(ncol_tile):
            i_end = min((i + 1) * block_row, rows)
            j_end = min((j + 1) * block_col, cols)

            threshold_oversample[i*block_row:i_end, j*block_col:j_end] = \
                threshold_tile[i, j]

            # Draw the tile rectangle
            plt.plot([j*block_col, j_end, j_end, j*block_col, j*block_col],
                     [i*block_row, i*block_row, i_end, i_end, i*block_row],
                     'black')

    threshold_oversample[threshold_oversample == -50] = np.nan
    plt.imshow(threshold_oversample, alpha=0.3, cmap='jet',
               vmin=-20, vmax=-14)

    plt.savefig(os.path.join(output_dir, fig_name))

    plt.close()


def block_threshold_visualization_rg(
        intensity,
        threshold_dict,
        outputdir,
        figname):
    """
    Visualize an intensity image overlaid with threshold values from
    provided blocks/subtiles.

    Parameters
    -----------
    intensity : numpy.ndarray
        2D or 3D array representing the intensity of the image.
        If 3D, the first dimension is considered as the band index.
    threshold_dict : dict
        A dictionary containing:
        * 'array': A nested list of threshold values for each band and block.
        * 'subtile_coord': A nested list of block coordinates for each band
           and block, in the format [[start_row, end_row, start_col, end_col],
           ...].
    outputdir : str
        Path to the directory where visualizations will be saved.
    figname : str
        Base name for the saved visualization figures.

    Returns
    --------
    None. The visualized figures are saved to the specified directory.
    """
    # Determine the dimensions and the number of bands based on the shape of
    # the intensity array
    if len(intensity.shape) == 2:
        rows, cols = intensity.shape
        bands = [intensity]
    else:
        bands = [intensity[i] for i in range(intensity.shape[0])]
        _, rows, cols = np.shape(intensity)

    for band_index, band in enumerate(bands):
        intensity_db = 10 * np.log10(band)

        plt.figure(figsize=(20, 20))
        vmin = np.nanpercentile(intensity_db, 5)
        vmax = np.nanpercentile(intensity_db, 95)

        # Display the main intensity image
        plt.imshow(intensity_db, cmap='gray', vmin=vmin, vmax=vmax)

        # Prepare a matrix for the overlaid threshold values
        threshold_overlay = np.full((rows, cols), np.nan)

        for threshold, coords in zip(
             threshold_dict['array'][band_index],
             threshold_dict['subtile_coord'][band_index]):

            start_row, end_row, start_col, end_col = coords
            threshold_overlay[start_row:end_row, start_col:end_col] = threshold

            # Draw a block boundary for visualization
            plt.plot([start_col, end_col, end_col, start_col, start_col],
                     [start_row, start_row, end_row, end_row, start_row],
                     'black')

        # Overlay the threshold values on top of the intensity image
        plt.imshow(threshold_overlay,
                   alpha=0.3, cmap='jet',
                   vmin=-20, vmax=-14)

        # Save the visualization to file
        plt.savefig(os.path.join(outputdir, f'{figname}_{band_index}'))
        plt.close()


def _compute_browse_array(
        masked_interpreted_water_layer,
        flag_collapse_wtr_classes=True,
        exclude_inundated_vegetation=False,
        set_not_water_to_nodata=False,
        set_hand_mask_to_nodata=False,
        set_layover_shadow_to_nodata=False,
        set_ocean_masked_to_nodata=True):
    """
    Generate a version of the WTR layer where the
    pixels marked with dark land and bright water in the CLOUD layer
    are designated with unique values per dswx_hls.py constants (see notes).

    Parameters
    ----------
    masked_interpreted_water_layer : numpy.ndarray
        interpreted water layer
        (i.e. the DSWx-S1 WTR layer)
    flag_collapse_wtr_classes : bool
        Collapse interpreted layer water classes following standard
        DSWx-S1 product water classes
    exclude_inundated_vegetation : bool
        True to exclude Inundated vegetation
        in output layer and instead display them as Not Water.
        False to display these pixels as PSW. Default is False.
    set_not_water_to_nodata : bool
        How to code the Not Water pixels. Defaults to False. Options are:
            True : Not Water pixels will be marked with UINT8_FILL_VALUE
            False : Not Water will remain WATER_NOT_WATER_CLEAR
    set_hand_mask_to_nodata : bool
        How to code the hand mask pixels. Defaults to False. Options are:
            True : cloud pixels will be marked with UINT8_FILL_VALUE
            False : cloud will remain WTR_CLOUD_MASKED
    set_layover_shadow_to_nodata : bool
        How to code the snow pixels. Defaults to False. Options are:
            True : snow pixels will be marked with UINT8_FILL_VALUE
            False : snow will remain WTR_SNOW_MASKED
   set_ocean_masked_to_nodata : bool
        How to code the ocean-masked pixels. Defaults to True. Options are:
            True : ocean-masked pixels will be marked with UINT8_FILL_VALUE
            False : ocean-masked will remain WTR_OCEAN_MASKED

    Returns
    -------
    browse_arr : numpy.ndarray
        Interpreted water layer adjusted for the input parameters provided.
    """

    # Create a copy of the masked_interpreted_water_layer.
    browse_arr = masked_interpreted_water_layer.copy()

    if flag_collapse_wtr_classes:
        browse_arr = _collapse_wtr_classes(browse_arr)

    # Discard the Partial Surface Water Aggressive class
    if exclude_inundated_vegetation:
        browse_arr[
            browse_arr == band_assign_value_dict['inundated_vegetation']] = \
                band_assign_value_dict['water']

    if set_not_water_to_nodata:
        browse_arr[
            browse_arr == band_assign_value_dict['nonwater']] = \
            band_assign_value_dict['no_data']

    if set_hand_mask_to_nodata:
        browse_arr[
            browse_arr == band_assign_value_dict['hand_mask']] = \
            band_assign_value_dict['no_data']

    if set_layover_shadow_to_nodata:
        browse_arr[
            browse_arr == band_assign_value_dict['layover_shadow_mask']] = \
            band_assign_value_dict['no_data']

    if set_ocean_masked_to_nodata:
        browse_arr[
            browse_arr == band_assign_value_dict['ocean_mask']] = \
            band_assign_value_dict['no_data']

    return browse_arr


def _collapse_wtr_classes(interpreted_layer):
    """
       Collapse interpreted layer classes onto final DSWx-SAR
        product WTR classes

       Parameters
       ----------
       interpreted_layer: np.ndarray
              Interpreted layer

       Returns
       -------
       collapsed_interpreted_layer: np.ndarray
              Interpreted layer with collapsed classes
    """
    collapsed_interpreted_layer = np.full_like(
        interpreted_layer,
        band_assign_value_dict['no_data'])
    for original_value, new_value in collapse_wtr_classes_dict.items():
        collapsed_interpreted_layer[interpreted_layer == original_value] = \
            new_value
    return collapsed_interpreted_layer


def _save_array(input_array, output_file, dswx_metadata_dict, geotransform,
                projection, description=None, scratch_dir='.',
                output_files_list=None, output_dtype=gdal.GDT_Byte,
                ctable=None, no_data_value=None):
    """Save a generic DSWx-SAR layer
    (e.g., diagnostic layer, shadow layer, etc.)

       Parameters
       ----------
       input_array: numpy.ndarray
              DSWx-SAR layer to be saved
       output_file: str
              Output filename
       dswx_metadata_dict: dict
              Metadata dictionary to be written into the output file
       geotransform: numpy.ndarray
              Geotransform describing the output file geolocation
       projection: str
              Output file's projection
       description: str (optional)
              Band description
       scratch_dir: str (optional)
              Directory for temporary files
       output_files_list: list (optional)
              Mutable list of output files
       output_dtype: gdal.DataType
              GDAL data type
       ctable: GDAL ColorTable object
              GDAL ColorTable object
       no_data_value: numeric
              No data value
    """
    os.makedirs(scratch_dir, exist_ok=True)

    shape = input_array.shape
    driver = gdal.GetDriverByName("GTiff")
    gdal_ds = driver.Create(output_file, shape[1], shape[0], 1, output_dtype)
    if dswx_metadata_dict is not None:
        gdal_ds.SetMetadata(dswx_metadata_dict)
    gdal_ds.SetGeoTransform(geotransform)
    gdal_ds.SetProjection(projection)
    raster_band = gdal_ds.GetRasterBand(1)
    raster_band.WriteArray(input_array)
    if no_data_value is not None:
        raster_band.SetNoDataValue(no_data_value)

    if description is not None:
        raster_band.SetDescription(description)

    if ctable is not None:
        raster_band.SetRasterColorTable(ctable)
        raster_band.SetRasterColorInterpretation(
                gdal.GCI_PaletteIndex)

    gdal_ds.FlushCache()
    gdal_ds = None

    _save_as_cog(output_file, scratch_dir, logger)

    if output_files_list is not None:
        output_files_list.append(output_file)
    logger.info(f'file saved: {output_file}')


def geotiff2png(src_geotiff_filename,
                dest_png_filename,
                output_height=None,
                output_width=None,
                logger=None,
                ):
    """
    Convert a GeoTIFF file to a png file.

    Parameters
    ----------
    src_geotiff_filename : str
        Name (with path) of the source geotiff file to be
        converted. This file must already exist.
    dest_png_filename : str
        Name (with path) for the output .png file
    output_height : int, optional.
        Height in Pixels for the output png. If not provided,
        will default to the height of the source geotiff.
    output_width : int, optional.
        Width in Pixels for the output png. If not provided,
        will default to the width of the source geotiff.
    logger : Logger, optional
        Logger for the project

    """
    # Load the source dataset
    gdal_ds = gdal.Open(src_geotiff_filename, gdal.GA_ReadOnly)

    # Set output height
    if output_height is None:
        output_height = gdal_ds.GetRasterBand(1).YSize

    # Set output height
    if output_width is None:
        output_width = gdal_ds.GetRasterBand(1).XSize
    # select the resampling algorithm to use based on dtype

    gdal_dtype = gdal_ds.GetRasterBand(1).DataType
    dtype_name = gdal.GetDataTypeName(gdal_dtype).lower()
    is_integer = 'byte' in dtype_name or 'int' in dtype_name

    if is_integer:
        resamp_algorithm = 'NEAREST'
    else:
        resamp_algorithm = 'CUBICSPLINE'

    del gdal_ds  # close the dataset (Python object and pointers)

    # Do not output the .aux.xml file alongside the PNG
    gdal.SetConfigOption('GDAL_PAM_ENABLED', 'NO')

    # Translate the existing geotiff to the .png format
    gdal.Translate(dest_png_filename,
                   src_geotiff_filename,
                   format='PNG',
                   height=output_height,
                   width=output_width,
                   resampleAlg=resamp_algorithm,
                   nogcp=True,  # do not print GCPs
                   )

    if logger is None:
        logger = logging.getLogger('dswx_sar')
    logger.info(f'Browse Image PNG created: {dest_png_filename}')


def create_browse_image(water_geotiff_filename,
                        output_dir_path,
                        browser_filename,
                        browse_image_height,
                        browse_image_width,
                        scratch_dir,
                        flag_collapse_wtr_classes=True,
                        exclude_inundated_vegetation=False,
                        set_not_water_to_nodata=False,
                        set_hand_mask_to_nodata=False,
                        set_layover_shadow_to_nodata=False,
                        set_ocean_masked_to_nodata=False,
                        save_tif_to_output_dir=False):
    """
    Process a water-related GeoTIFF file to create a browse image.

    The function performs the following steps:
    - Opens the specified GeoTIFF file and reads the water layer.
    - Extracts relevant metadata for geospatial referencing.
    - Computes a browse array based on various masking and data classification
      criteria.
    - Forms a color table for data visualization.
    - Saves the processed data as a new GeoTIFF file in a scratch directory.
    - Converts the GeoTIFF to a PNG file, resized to the specified dimensions.

    Parameters
    ----------
    water_geotiff_filename : str
        Path to the input water-related GeoTIFF file.
    output_dir_path : str
        Directory path for saving the output PNG file.
    browser_filename : str
        Filename for the output browse image PNG.
    browse_image_height : int
        Desired height of the output browse image.
    browse_image_width : int
        Desired width of the output browse image.
    scratch_dir : str
        Directory path for temporary storage during processing.
    flag_collapse_wtr_classes : bool, optional
        If True, collapses water classes. Default is True.
    exclude_inundated_vegetation : bool, optional
        If True, excludes inundated vegetation from the processing.
        Default is False.
    set_not_water_to_nodata : bool, optional
        If True, sets non-water pixels to NoData. Default is False.
    set_hand_mask_to_nodata : bool, optional
        If True, sets HAND mask pixels to NoData. Default is False.
    set_layover_shadow_to_nodata : bool, optional
        If True, sets layover and shadow pixels to NoData. Default is False.
    set_ocean_masked_to_nodata : bool, optional
        If True, sets ocean-masked pixels to NoData. Default is False.
    save_tif_to_output_dir : bool, optional
        If True, save browse GeoTIff to output directory.

    Returns
    --------
    None
    """
    # # Build the browse image
    # # Create the source image as a geotiff
    # # Reason: gdal.Create() cannot currently create .png files, so we
    # # must start from a GeoTiff, etc.
    # # Source: https://gis.stackexchange.com/questions/132298/gdal-c-api-how-to-create-png-or-jpeg-from-scratch
    with rasterio.open(water_geotiff_filename) as src:
        wtr_layer = src.read(1)
    meta_info = get_meta_from_tif(water_geotiff_filename)

    browse_arr = _compute_browse_array(
        masked_interpreted_water_layer=wtr_layer,  # WTR layer
        flag_collapse_wtr_classes=flag_collapse_wtr_classes,
        exclude_inundated_vegetation=exclude_inundated_vegetation,
        set_not_water_to_nodata=set_not_water_to_nodata,
        set_hand_mask_to_nodata=set_hand_mask_to_nodata,
        set_layover_shadow_to_nodata=set_layover_shadow_to_nodata,
        set_ocean_masked_to_nodata=set_ocean_masked_to_nodata,)

    # Form color table
    browse_ctable = get_interpreted_dswx_s1_ctable()
    if save_tif_to_output_dir:
        browse_image_geotiff_filename = os.path.join(
            output_dir_path, f'{browser_filename}.tif')
    else:
        browse_image_geotiff_filename = os.path.join(
            scratch_dir, f'{browser_filename}.tif')

    _save_array(
        input_array=browse_arr,
        output_file=browse_image_geotiff_filename,
        dswx_metadata_dict=None,
        geotransform=meta_info['geotransform'],
        projection=meta_info['projection'],
        scratch_dir=scratch_dir,
        output_dtype=gdal.GDT_Byte,  # unsigned int 8
        ctable=browse_ctable,
        no_data_value=band_assign_value_dict['no_data'])

    # Convert the geotiff to a resized PNG to create the browse image PNG
    geotiff2png(
        src_geotiff_filename=browse_image_geotiff_filename,
        dest_png_filename=os.path.join(output_dir_path,
                                       f'{browser_filename}.png'),
        output_height=browse_image_height,
        output_width=browse_image_width,
        logger=logger
        )


def check_gdal_raster_s3(path_raster_s3: str, raise_error=True):
    '''
    Check if the GDAL raster in S3 bucket is available

    Parameter
    ---------
    path_raster_s3: str
        Path to the GDAL raster in S3 bucket starts with `/vsis3`
    raise_error: bool
        Raise an error when the file is not accessible, rather than
        returning a boolean flag

    Returns
    -------
    _: Bool
        True when the file is accessible; False otherwise.
        Optional when the parameter `raise_error` is `False`.

    Raises
    ------
    RuntimeError
        When the GDAL raster in AWS S3 is not available.
        Optional when the parameter `raise_error` is `True`.
    '''
    if not path_raster_s3.startswith('/vsis3/'):
        raise RuntimeError(f'The raster path {path_raster_s3} is not a '
                           'valid format for GDAL raster in S3 bucket')

    # Currently `gdal.DontUseExceptions()` is called in this code.
    # In that case, failed `gdal.Open()` will return None
    gdal_in = gdal.Open(path_raster_s3)

    is_gdal_file_exist = gdal_in is not None

    if not is_gdal_file_exist and raise_error:
        raise RuntimeError(f'GDAL raster "{path_raster_s3}" is not available.')

    return is_gdal_file_exist

def _calculate_output_bounds(geotransform,
                             width,
                             length,
                             output_spacing):
    """
    Calculate the bounding box coordinates adjusted to the nearest multiple of the specified output spacing.

    Parameters
    ----------
    geotransform : tuple
        GeoTransform tuple from a GDAL dataset, containing six coefficients.
    width : int
        The number of pixels in x-direction (width) of the dataset.
    length : int
        The number of pixels in y-direction (length) of the dataset.
    output_spacing : float
        Desired spacing for the output, which adjusts the bounding box dimensions.

    Returns
    -------
    list
        Adjusted bounding box coordinates [x_min, y_min, x_max, y_max].
    """
    gt0, gt1, gt2, gt3, gt4, gt5 = geotransform

    # Corner coordinates derived from geotransform + raster size
    # (no rotation assumed; if rotation exists, this needs a different approach)
    x0 = gt0
    y0 = gt3
    x1 = gt0 + width  * gt1
    y1 = gt3 + length * gt5

    xmin = min(x0, x1)
    xmax = max(x0, x1)
    ymin = min(y0, y1)
    ymax = max(y0, y1)

    s = float(abs(output_spacing))
    if not np.isfinite(s) or s <= 0:
        raise ValueError(f"Invalid output_spacing: {output_spacing}")

    # Snap outward so the bounds fully cover the original area
    xmin_s = math.floor(xmin / s) * s
    ymin_s = math.floor(ymin / s) * s
    xmax_s = math.ceil (xmax / s) * s
    ymax_s = math.ceil (ymax / s) * s

    return [xmin_s, ymin_s, xmax_s, ymax_s]


def _perform_warp_in_memory(input_file,
                            output_spacing,
                            output_bounds,
                            scratch,
                            debug=False):
    """
    Perform a geospatial warp operation on an input file using GDAL, creating an in-memory output
    dataset with specified spatial resolution and bounding box.

    Parameters
    ----------
    input_file : str
        Path to the input file to be warped.
    output_spacing : float
        The resolution (pixel size) to be applied in the warp operation.
    output_bounds : list
        The bounding box coordinates where the output will be clipped.
    scratch : str
        Path for the scratch directory. The temp file may be saved. 
    debug : bool
        Boolean to eanble/disable the debug mode
    
    Returns
    -------
    gdal.Dataset
        An in-memory GDAL dataset representing the warped output.
    """
    input_ds = gdal.Open(input_file)
    if not input_ds:
        raise ValueError("Failed to open input dataset.")

    # Perform the warp operation
    if debug:
        warp_options = gdal.WarpOptions(
            xRes=output_spacing,
            yRes=-output_spacing,
            outputBounds=output_bounds,
            resampleAlg='nearest',
            format='GTIFF'  # Use memory as the output format
        )
        output_ds = gdal.Warp(f'{scratch}/debug_output.tif', input_ds, options=warp_options)
    else:
        warp_options = gdal.WarpOptions(
            xRes=output_spacing,
            yRes=-output_spacing,
            outputBounds=output_bounds,
            resampleAlg='nearest',
            format='MEM'  # Use memory as the output format
        )
        output_ds = gdal.Warp('', input_ds, options=warp_options)

    if not output_ds:
        raise ValueError("Warp operation failed to produce an output dataset.")

    num_bands = output_ds.RasterCount
    if num_bands == 1:
        return output_ds.GetRasterBand(1).ReadAsArray()  # Only one band
    else:
        # Create an empty list to store each band's array
        band_arrays = []
        for band in range(1, num_bands + 1):
            band_data = output_ds.GetRasterBand(band).ReadAsArray()
            band_arrays.append(band_data)
        # Stack arrays along a new dimension for multiple bands
        return np.stack(band_arrays, axis=0)


def partial_water_product(input_file,
                          output_spacing,
                          scratch_dir,
                          target_label,
                          threshold,
                          logger=None):
    """
    Generates a water product from a satellite image, identifying areas
    of full and partial water based on specified thresholding of aggregated pixel values.

    Parameters
    ----------
    input_file : str
        Path to the input satellite image file.
    output_file : str
        Base name for the output file that will be generated.
    scratch_dir : str
        Directory to store intermediate and output files.
    output_spacing : float
        The pixel spacing for the output file.
    target_label : int
        The label value used to identify relevant pixels in the image aggregation.
    threshold : float
        Threshold value used to differentiate between full and partial water.

    Returns
    -------
    ndarray
        An array representing the processed image with designated labels
        for water presence.
    """
    meta_info = get_meta_from_tif(input_file)
    geotransform = meta_info['geotransform']

    # Since the pixel spacing of input and output are different,
    # the spatial extents should be adjusted to align the grid.
    output_bounds = _calculate_output_bounds(geotransform,
                                             meta_info['width'],
                                             meta_info['length'],
                                             output_spacing)

    output_array = _perform_warp_in_memory(input_file,
                                           output_spacing,
                                           output_bounds,
                                           scratch=scratch_dir,
                                           debug=False)

    input_spacing = geotransform[1]
    # Assumption of this function is that the spatial spacings are integer
    intermediate_spacing = math.gcd(int(input_spacing),
                                    int(output_spacing))

    high_res_image = _perform_warp_in_memory(input_file,
                                             intermediate_spacing,
                                             output_bounds,
                                             scratch=scratch_dir,
                                             debug=False)
    target_high_binary = high_res_image == target_label
    water = _aggregate_10m_to_30m_conv(target_high_binary,
                                       int(output_spacing / intermediate_spacing),
                                       normalize_flag=False)
    
    if intermediate_spacing == output_spacing:
        if logger is not None:
            logger.info('Partial Surface water was disable due to same spacings in input and output.')
        threshold = 1

    full_water = water >= threshold
    partial_water = (water < threshold) & (water > 0)

    output_array[full_water] = band_assign_value_dict['water']
    output_array[partial_water] = band_assign_value_dict['partial_water']

    return output_array


def _aggregate_10m_to_30m_conv(image, ratio, normalize_flag):
    """
    Aggregate pixel values in an image to a lower resolution based on
    a specified target label and convolution with a normalization option.
    The output is a downsampled image showing the density of the target
    label within blocks of the original image.

    Parameters
    ----------
    image : ndarray
        The input binary image where the specific label is being targeted.
    ratio : int
        The size and downsample factor represented by the kernel size (e.g., 3 for a 3x3 kernel).
    normalize_flag : bool
        A flag to determine whether to normalize the kernel by its area (True) or use a simple
        summation (False).

    Returns
    -------
    aggregated_data : ndarray
        An aggregated binary image of lower resolution, indicating the density of the target
        label within each block of the original image.
    """
    # Define a 3x3 kernel where all values are 1
    kernel = np.ones((ratio, ratio), dtype=np.int32)

    # Perform the convolution with 'valid' mode to only keep full 3x3 blocks
    aggregated_data = convolve2d(image, kernel, mode='same')

    # Since the convolution is done with stride 1,
    # we need to downsample the result by a factor of ratio
    aggregated_data = aggregated_data[ratio//2::ratio,
                                      ratio//2::ratio]
    if normalize_flag:
        valid_area = image > 0
        pixel_count = convolve2d(valid_area, kernel, mode='same')
        pixel_count = pixel_count[ratio//2::ratio,
                                  ratio//2::ratio]

        aggregated_data = aggregated_data /pixel_count

    return aggregated_data


def _aggregate_10m_to_30m_fast(image: np.ndarray, ratio: int, normalize_flag: bool):
    """
    Fast box-sum aggregation + stride sampling.
    Matches: convolve2d(image, ones, mode='same') then [ratio//2::ratio, ratio//2::ratio]
    """
    # Make sure we are working in float for normalization robustness
    img = image.astype(np.float32, copy=False)

    # uniform_filter gives the mean; multiply by area to get sum
    area = float(ratio * ratio)
    summed = uniform_filter(img, size=ratio, mode="constant", cval=0.0) * area

    s = ratio // 2
    aggregated = summed[s::ratio, s::ratio]

    if normalize_flag:
        valid = (img > 0).astype(np.float32, copy=False)
        count = uniform_filter(valid, size=ratio, mode="constant", cval=0.0) * area
        count = count[s::ratio, s::ratio]

        # avoid divide-by-zero
        aggregated = np.divide(
            aggregated, count,
            out=np.zeros_like(aggregated, dtype=np.float32),
            where=(count > 0)
        )

    return aggregated


def _warp_to_geotiff_low_memory(
        input_file,
        output_file,
        output_spacing,
        output_bounds,
        resample_alg='nearest',
        output_type=None,
        dst_nodata=None,
        num_threads=1,
        warp_memory_limit_mb=256):
    """Warp input raster to a tiled GeoTIFF with controlled memory usage."""

    input_ds = gdal.Open(input_file, gdal.GA_ReadOnly)
    if input_ds is None:
        raise RuntimeError(f'Failed to open input dataset: {input_file}')

    input_band = input_ds.GetRasterBand(1)

    if output_type is None:
        output_type = input_band.DataType

    if dst_nodata is None:
        dst_nodata = input_band.GetNoDataValue()

    create_options = [
        'TILED=YES',
        'BLOCKXSIZE=512',
        'BLOCKYSIZE=512',
        'COMPRESS=DEFLATE',
        'PREDICTOR=2',
        'ZLEVEL=6',
        'BIGTIFF=IF_SAFER',
    ]

    warp_options = gdal.WarpOptions(
        xRes=output_spacing,
        yRes=-output_spacing,
        outputBounds=output_bounds,
        resampleAlg=resample_alg,
        outputType=output_type,
        srcNodata=dst_nodata,
        dstNodata=dst_nodata,
        format='GTiff',
        multithread=(str(num_threads) != '1'),
        warpMemoryLimit=warp_memory_limit_mb,
        creationOptions=create_options,
        warpOptions=[
            f'NUM_THREADS={num_threads}',
            'INIT_DEST=NO_DATA',
        ],
    )

    out_ds = gdal.Warp(
        output_file,
        input_ds,
        options=warp_options
    )

    if out_ds is None:
        raise RuntimeError(f'GDAL warp failed: {input_file} -> {output_file}')

    out_ds.FlushCache()
    out_ds = None
    input_band = None
    input_ds = None

    return output_file


def _read_band_with_padding(
        band,
        xoff,
        yoff,
        xsize,
        ysize,
        pad_value=0):
    """Read a GDAL block with zero padding outside raster bounds."""

    raster_xsize = band.XSize
    raster_ysize = band.YSize

    out = np.full((ysize, xsize), pad_value, dtype=np.uint8)

    src_x0 = max(xoff, 0)
    src_y0 = max(yoff, 0)
    src_x1 = min(xoff + xsize, raster_xsize)
    src_y1 = min(yoff + ysize, raster_ysize)

    if src_x1 <= src_x0 or src_y1 <= src_y0:
        return out

    read_xsize = src_x1 - src_x0
    read_ysize = src_y1 - src_y0

    arr = band.ReadAsArray(
        src_x0,
        src_y0,
        read_xsize,
        read_ysize
    )

    dst_x0 = src_x0 - xoff
    dst_y0 = src_y0 - yoff

    out[
        dst_y0:dst_y0 + read_ysize,
        dst_x0:dst_x0 + read_xsize
    ] = arr.astype(out.dtype, copy=False)

    return out


def _apply_dswx_ni_wtr_color_table(output_file):
    """Apply DSWx-NI WTR color table to an existing GeoTIFF."""

    ds = gdal.Open(output_file, gdal.GA_Update)
    if ds is None:
        raise RuntimeError(f'Could not open output file: {output_file}')

    band = ds.GetRasterBand(1)

    dswx_ctable = get_interpreted_dswx_ni_wtr_ctable()

    band.SetRasterColorTable(dswx_ctable)
    band.SetRasterColorInterpretation(gdal.GCI_PaletteIndex)
    band.SetNoDataValue(band_assign_value_dict['no_data'])

    band.FlushCache()
    band = None

    ds.FlushCache()
    ds = None


def partial_water_product_blockwise(
        input_file,
        output_spacing,
        scratch_dir,
        target_label,
        threshold,
        output_file=None,
        logger=None,
        lines_per_block=512,
        num_threads=1,
        warp_memory_limit_mb=256,
        keep_temp=False):
    """
    Generate partial surface water product using block-wise processing.

    This version avoids full in-memory warped arrays.

    Parameters
    ----------
    input_file : str
        Input WTR GeoTIFF.
    output_spacing : float
        Output spacing.
    scratch_dir : str
        Scratch directory.
    target_label : int
        Label value to aggregate, usually open water label 1.
    threshold : float
        Threshold for full water.
    output_file : str, optional
        Output GeoTIFF path. If None, a path is generated in scratch_dir.
    logger : logging.Logger, optional
        Logger.
    lines_per_block : int
        Number of output lines to process per block.
    num_threads : int
        GDAL warp threads. Use 1 or 2 for lower memory.
    warp_memory_limit_mb : int
        GDAL warp memory limit.
    keep_temp : bool
        If True, keep intermediate warped files.

    Returns
    -------
    str
        Path to the block-wise partial water GeoTIFF.
    """
    os.makedirs(scratch_dir, exist_ok=True)

    meta_info = get_meta_from_tif(input_file)
    geotransform = meta_info['geotransform']

    output_bounds = _calculate_output_bounds(
        geotransform,
        meta_info['width'],
        meta_info['length'],
        output_spacing
    )

    input_spacing = geotransform[1]

    intermediate_spacing = math.gcd(
        int(input_spacing),
        int(output_spacing)
    )

    ratio = int(output_spacing / intermediate_spacing)

    if ratio < 1:
        raise ValueError(
            f'Invalid ratio: output_spacing={output_spacing}, '
            f'intermediate_spacing={intermediate_spacing}'
        )

    if intermediate_spacing == output_spacing:
        if logger is not None:
            logger.info(
                'Partial surface water was disabled because input/output '
                'aggregation spacing is the same.'
            )
        threshold = 1

    uid = uuid.uuid4().hex[:8]

    if output_file is None:
        output_file = os.path.join(
            scratch_dir,
            f'partial_water_blockwise_{uid}.tif'
        )

    base_warp_path = os.path.join(
        scratch_dir,
        f'partial_water_base_{uid}.tif'
    )

    highres_warp_path = os.path.join(
        scratch_dir,
        f'partial_water_highres_{uid}.tif'
    )

    if logger is not None:
        logger.info('Warping base WTR product to output spacing.')
        logger.info(f'    output spacing: {output_spacing}')

    # Equivalent to old:
    # output_array = _perform_warp_in_memory(... output_spacing ...)
    _warp_to_geotiff_low_memory(
        input_file=input_file,
        output_file=base_warp_path,
        output_spacing=output_spacing,
        output_bounds=output_bounds,
        resample_alg='nearest',
        num_threads=num_threads,
        warp_memory_limit_mb=warp_memory_limit_mb
    )

    if logger is not None:
        logger.info('Warping WTR product to intermediate spacing.')
        logger.info(f'    intermediate spacing: {intermediate_spacing}')

    # Equivalent to old:
    # high_res_image = _perform_warp_in_memory(... intermediate_spacing ...)
    _warp_to_geotiff_low_memory(
        input_file=input_file,
        output_file=highres_warp_path,
        output_spacing=intermediate_spacing,
        output_bounds=output_bounds,
        resample_alg='nearest',
        num_threads=num_threads,
        warp_memory_limit_mb=warp_memory_limit_mb
    )

    base_ds = gdal.Open(base_warp_path, gdal.GA_ReadOnly)
    high_ds = gdal.Open(highres_warp_path, gdal.GA_ReadOnly)

    if base_ds is None:
        raise RuntimeError(f'Could not open base warped file: {base_warp_path}')
    if high_ds is None:
        raise RuntimeError(f'Could not open high-res warped file: {highres_warp_path}')

    base_band = base_ds.GetRasterBand(1)
    high_band = high_ds.GetRasterBand(1)

    xsize_out = base_ds.RasterXSize
    ysize_out = base_ds.RasterYSize

    driver = gdal.GetDriverByName('GTiff')

    create_options = [
        'TILED=YES',
        'BLOCKXSIZE=512',
        'BLOCKYSIZE=512',
        'COMPRESS=DEFLATE',
        'PREDICTOR=2',
        'ZLEVEL=6',
        'BIGTIFF=IF_SAFER',
        'NBITS=8',
    ]

    out_ds = driver.Create(
        output_file,
        xsize_out,
        ysize_out,
        1,
        base_band.DataType,
        options=create_options
    )

    if out_ds is None:
        raise RuntimeError(f'Could not create output file: {output_file}')

    out_ds.SetGeoTransform(base_ds.GetGeoTransform())
    out_ds.SetProjection(base_ds.GetProjection())

    out_band = out_ds.GetRasterBand(1)
    out_band.SetNoDataValue(base_band.GetNoDataValue())

    # For convolution with mode='same' and sampling [ratio//2::ratio],
    # each output pixel corresponds to a high-res center pixel:
    #
    #     high_index = ratio // 2 + output_index * ratio
    #
    # We need a halo around the high-res block.
    halo = ratio // 2
    sample_offset = ratio // 2

    if logger is not None:
        logger.info('Computing partial surface water block-wise.')
        logger.info(f'    ratio: {ratio}')
        logger.info(f'    lines_per_block: {lines_per_block}')

    for yoff_out in range(0, ysize_out, lines_per_block):
        ysize_block_out = min(lines_per_block, ysize_out - yoff_out)

        # Read base output block.
        out_block = base_band.ReadAsArray(
            0,
            yoff_out,
            xsize_out,
            ysize_block_out
        )

        if out_block is None:
            raise RuntimeError(
                f'Failed to read base block at yoff={yoff_out}'
            )

        out_block = out_block.astype(np.uint8, copy=True)

        # Corresponding high-res window.
        #
        # Need all high-res pixels that contribute to output rows:
        # yoff_out ... yoff_out + ysize_block_out - 1
        #
        # high center rows:
        # sample_offset + yoff_out * ratio
        # through
        # sample_offset + (yoff_out + ysize_block_out - 1) * ratio
        #
        # With halo around centers.
        high_yoff = yoff_out * ratio
        high_ysize = ysize_block_out * ratio

        high_xoff = 0
        high_xsize = xsize_out * ratio

        high_yoff_read = high_yoff - halo
        high_xoff_read = high_xoff - halo

        high_ysize_read = high_ysize + 2 * halo
        high_xsize_read = high_xsize + 2 * halo

        nodata_value = high_band.GetNoDataValue()
        if nodata_value is None:
            nodata_value = band_assign_value_dict['no_data']

        high_block = _read_band_with_padding(
            high_band,
            xoff=high_xoff_read,
            yoff=high_yoff_read,
            xsize=high_xsize_read,
            ysize=high_ysize_read,
            pad_value=nodata_value
        )
        valid_high_binary = high_block != nodata_value
        target_high_binary = high_block == target_label

        # Aggregate only this high-res block.
        #
        # This mirrors:
        # convolve2d(image, ones, mode='same')
        # then [ratio//2::ratio, ratio//2::ratio]
        #
        # Because we added halo, the valid sampled area starts at:
        # sample_offset + halo
        # relative to high_block.
        water_count = _aggregate_10m_to_30m_fast(
            target_high_binary,
            ratio,
            normalize_flag=False
        )
        valid_count = _aggregate_10m_to_30m_fast(
            valid_high_binary,
            ratio,
            normalize_flag=False
        )
        # Due to padding/edge behavior, crop to exact output block shape.
        water_count = water_count[:ysize_block_out, :xsize_out]
        valid_count = valid_count[:ysize_block_out, :xsize_out]

        area = ratio * ratio
        min_valid_count = area  # or int(np.ceil(0.8 * area))
        sufficient_valid = valid_count >= min_valid_count

        full_water = sufficient_valid & (water_count >= threshold)
        partial_water = sufficient_valid & (water_count < threshold) & (water_count > 0)

        out_block[full_water] = band_assign_value_dict['water']
        out_block[partial_water] = band_assign_value_dict['partial_water']

        out_block[~sufficient_valid] = band_assign_value_dict['no_data']

        out_band.WriteArray(
            out_block,
            xoff=0,
            yoff=yoff_out
        )

    out_band.FlushCache()
    out_band = None

    out_ds.FlushCache()
    out_ds = None
    _apply_dswx_ni_wtr_color_table(output_file)
    base_band = None
    high_band = None
    base_ds = None
    high_ds = None

    if not keep_temp:
        for temp_path in [base_warp_path, highres_warp_path]:
            try:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            except OSError:
                if logger is not None:
                    logger.warning(f'Could not remove temp file: {temp_path}')

    return output_file


def majority_element(num_list):
    """
    Determine the majority element in a list
    Parameters
    ----------
    num_list : List[int]
        A list of integers where the majority element needs to be determined.

    Returns
    -------
    int:
        The majority element in the list. If no majority exists,
        it may return any element from the list.
    """

    counter = Counter(np.array(num_list))
    most_common = counter.most_common()
    most_freq_elem = most_common[0][0]

    return most_freq_elem


def iter_windows(xsize, ysize, block_x, block_y):
    for yoff in range(0, ysize, block_y):
        ywin = min(block_y, ysize - yoff)
        for xoff in range(0, xsize, block_x):
            xwin = min(block_x, xsize - xoff)
            yield xoff, yoff, xwin, ywin


def create_gtiff_1band(path, xsize, ysize, gdal_type, geotransform, projection,
                       nodata=None, tiled=True, blockx=512, blocky=512,
                       compress="DEFLATE", zlevel=6, predictor=2, bigtiff="IF_SAFER",
                       nbits=None):
    drv = gdal.GetDriverByName("GTiff")
    opts = []
    if tiled:
        opts += ["TILED=YES", f"BLOCKXSIZE={blockx}", f"BLOCKYSIZE={blocky}"]
    opts += [f"COMPRESS={compress}", f"PREDICTOR={predictor}", f"ZLEVEL={zlevel}", f"BIGTIFF={bigtiff}"]
    if nbits is not None:
        opts.append(f"NBITS={nbits}")

    ds = drv.Create(path, xsize, ysize, 1, gdal_type, options=opts)
    if ds is None:
        raise RuntimeError(f"Failed to create {path}")
    ds.SetGeoTransform(geotransform)
    ds.SetProjection(projection)
    band = ds.GetRasterBand(1)
    if nodata is not None:
        band.SetNoDataValue(nodata)
    return ds, band
