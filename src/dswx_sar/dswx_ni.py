#!/usr/bin/env python

import logging
import time

from dswx_sar.nisar.dswx_ni_runconfig import (
    _get_parser,
    RunConfig,
    DSWX_NI_POL_DICT)

from dswx_sar.common import _generate_log
from dswx_sar.nisar import (
    detect_inundated_vegetation,
    fuzzy_value_computation,
    initial_threshold,
    masking_with_ancillary,
    mosaic_gcov_frame, 
    pre_processing, 
    save_mgrs_tiles_ni, 
    refine_with_bimodality,
    region_growing,
    )
from dswx_sar.nisar.backscatter_coherence_contrast import iv_enabled

logger = logging.getLogger('dswx_sar')


def dswx_ni_workflow(cfg):

    t_all = time.time()
    processing_cfg = cfg.groups.processing
    pol_list = processing_cfg.polarizations
    pol_mode = processing_cfg.polarization_mode
    nisar_uni_mode = processing_cfg.nisar_uni_mode
    input_list = cfg.groups.input_file_group.input_file_path
    dswx_workflow = processing_cfg.dswx_workflow

    logger.info("")
    logger.info("Starting DSWx-NI algorithm")
    logger.info(f"Number of RTC products: {len(input_list)}")
    logger.info(f"Polarizations : {pol_list}")
    logger.info(f"Polarization Mode : {pol_mode}")
    logger.info(f"NISAR Processing Mode : {nisar_uni_mode}")

    def run_stage(name, module):
        start = time.perf_counter()
        result = module.run(cfg)
        logger.info(
            '[DSWX_STAGE] %s pol=%s elapsed=%.3f sec',
            name,
            processing_cfg.polarizations,
            time.perf_counter() - start,
        )
        return result

    # Create mosaic burst RTCs
    valid_pol_sets = run_stage('mosaic_gcov_frame', mosaic_gcov_frame)

    if pol_mode == 'MIX_SINGLE_POL':
        proc_pol_set = [DSWX_NI_POL_DICT['SV_POL'],
                        DSWX_NI_POL_DICT['SH_POL']]
    elif pol_mode == 'MIX_QD_DUAL_H_POL':
        proc_pol_set = [DSWX_NI_POL_DICT['QP_POL'],
                        DSWX_NI_POL_DICT['DH_POL']]
    elif pol_mode == 'MIX_QD_DUAL_V_POL':
        proc_pol_set = [DSWX_NI_POL_DICT['QP_POL'],
                        DSWX_NI_POL_DICT['DV_POL']]
    elif pol_mode == 'MIX_DUAL_H_DUAL_V_POL':
        proc_pol_set = [DSWX_NI_POL_DICT['DH_POL'],
                        DSWX_NI_POL_DICT['DV_POL']]

    # Add Full polarization mode
    # Add more scenarios to the above options
    # I need to verify frame1 : [HH, HV], frame2: [VH, VV]
    # Need to run for loop twice to generate 2 intermediate water products
    else:
        proc_pol_set = [pol_list]

    # Only process polarization groups represented by at least one valid frame.
    requested_pol_sets = proc_pol_set

    # Update proc_pol_set based on valid polarization check
    proc_pol_set = [
        pol_set
        for pol_set in requested_pol_sets
        if frozenset(pol_set) in valid_pol_sets
    ]

    for skipped in requested_pol_sets:
        if frozenset(skipped) not in valid_pol_sets:
            logger.warning('Skipping polarization group %s: no valid cropped GCOV pixels', skipped)
    if not proc_pol_set:
        logger.warning('No valid polarization groups; skipping DSWx-NI processing and tile saving')
        return

    for pol_set in proc_pol_set:
        processing_cfg.polarizations = pol_set
        # preprocessing (relocating ancillary data and filtering)
        run_stage('pre_processing', pre_processing)

        # Estimate threshold for given polarizations
        run_stage('initial_threshold', initial_threshold)

        # Fuzzy value computation
        run_stage('fuzzy_value_computation', fuzzy_value_computation)

        # Region Growing
        run_stage('region_growing', region_growing)

        if dswx_workflow == 'opera_dswx_ni':
            # Land use map
            run_stage('masking_with_ancillary', masking_with_ancillary)

            # Refinement
            run_stage('refine_with_bimodality', refine_with_bimodality)

            if iv_enabled(cfg, pol_set):

                run_stage(
                    'detect_inundated_vegetation', detect_inundated_vegetation
                )

    processing_cfg.polarizations = pol_list

    # The tile writer must not merge nonexistent outputs for skipped groups.
    original_pol_mode = processing_cfg.polarization_mode
    try:
        if len(proc_pol_set) == 1 and len(requested_pol_sets) > 1:
            surviving = proc_pol_set[0]
            processing_cfg.polarizations = surviving
            for mode_key in ('DH_POL', 'DV_POL', 'SH_POL', 'SV_POL', 'QP_POL'):
                if list(DSWX_NI_POL_DICT[mode_key]) == list(surviving):
                    processing_cfg.polarization_mode = mode_key
                    break
            else:
                raise ValueError(
                    f'Cannot determine single-group mode for {surviving}'
                )
            logger.info('Tile saving using surviving polarization group %s', surviving)
        run_stage('save_mgrs_tiles_ni', save_mgrs_tiles_ni)

    finally:
        processing_cfg.polarizations = pol_list
        processing_cfg.polarization_mode = original_pol_mode

    t_time_end = time.time()
    logger.info(f'total processing time: {t_time_end - t_all} sec')


def main():

    parser = _get_parser()
    args = parser.parse_args()
    cfg = RunConfig.load_from_yaml(args.input_yaml[0], 'dswx_ni', args)
    _generate_log.configure_log_file(cfg.groups.log_file)

    dswx_ni_workflow(cfg)


if __name__ == '__main__':
    '''run dswx_ni from command line'''
    main()
