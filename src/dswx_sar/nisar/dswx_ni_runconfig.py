import argparse
from dataclasses import dataclass
from functools import singledispatch
import h5py
import os
import sys
import logging
from types import SimpleNamespace
import numpy as np
import warnings
import yamale
from ruamel.yaml import YAML

import dswx_sar
from dswx_sar.common.read_h5_s3 import open_h5, file_exists
from dswx_sar.nisar.gunw_coherence import (
    split_inputs,
    coherence_filter_options,
)

logger = logging.getLogger('dswx_sar')

WORKFLOW_SCRIPTS_DIR = os.path.dirname(dswx_sar.__file__)

# Potential polarization scenarios for DSWx-S1
# NOTE: DO NOT CHANGE THE ORDER of the items in the dictionary below.
# TODO: Need to update dictionary for NISAR
DSWX_NI_POL_DICT = {
    'CO_POL': ['HH', 'VV'],
    'CROSS_POL': ['HV', 'VH'],
    'MIX_SINGLE_POL': ['HH', 'VV'],
    'DV_POL': ['VV', 'VH'],
    'SV_POL': ['VV'],
    'DH_POL': ['HH', 'HV'],
    'SH_POL': ['HH'],
    'QP_POL': ['HH', 'VV', 'HV', 'VH'],
    'MIX_QD_DUAL_H_POL': ['HH', 'VV', 'HV', 'VH'],
    'MIX_QD_DUAL_V_POL': ['HH', 'VV', 'HV', 'VH'],
    'MIX_DUAL_H_DUAL_V_POL': ['HH', 'VV', 'HV', 'VH'],
    }

# 2nd dictionary is for single frame only
DSWX_NI_SINGLE_FRAME_POL_DICT = {
    'SH_POL': ['HH'],
    'SV_POL': ['VV'],
    'DH_POL': ['HH', 'HV'],
    'DV_POL': ['VV', 'VH'],
    'CO_POL': ['HH', 'VV'],
    'CROSS_POL': ['HV', 'VH'],
    'QP_POL': ['HH', 'VV', 'HV', 'VH'],
    'DV_SH_POL': ['VV', 'VH', 'HH'],
    'DH_SV_POL': ['HH', 'HV', 'VV'],
    }

def _get_parser():
    parser = argparse.ArgumentParser(
        description='',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
        )

    # Input
    parser.add_argument('input_yaml',
                        type=str,
                        nargs='+',
                        help='Input YAML run configuration file')

    parser.add_argument('--debug_mode', action='store_true', default=False,
                        help='Print figures. Off/False by default.')

    parser.add_argument('--log',
                        '--log-file',
                        dest='log_file',
                        type=str,
                        help='Log file')

    return parser


def _deep_update(original, update):
    """Update default runconfig dict with user-supplied dict.
    Parameters
    ----------
    original : dict
        Dict with default options to be updated
    update: dict
        Dict with user-defined options used to update original/default
    Returns
    -------
    original: dict
        Default dictionary updated with user-defined options
    References
    ----------
    https://stackoverflow.com/questions/3232943/update-value-of-a-nested-dictionary-of-varying-depth
    """
    for key, val in update.items():
        if isinstance(val, dict):
            original[key] = _deep_update(original.get(key, {}), val)
        else:
            if val is not None:
                original[key] = val

    # return updated original
    return original


def load_validate_yaml(yaml_path: str, workflow_name: str) -> dict:
    """Initialize RunConfig class with options from given yaml file.
    Parameters
    ----------
    yaml_path : str
        Path to yaml file containing the options to load
    workflow_name: str
        Name of the workflow for which uploading default options
    """
    try:
        # Load schema corresponding to 'workflow_name' and to validate against
        schema_name = workflow_name
        schema = yamale.make_schema(
            f'{WORKFLOW_SCRIPTS_DIR}/schemas/{schema_name}.yaml',
            parser='ruamel')
    except:
        err_str = f'unable to load schema for workflow {workflow_name}.'
        logger.error(err_str)
        raise ValueError(err_str)

    # load yaml file or string from command line
    if os.path.isfile(yaml_path):
        try:
            data = yamale.make_data(yaml_path, parser='ruamel')
        except yamale.YamaleError as yamale_err:
            err_str = f'Yamale unable to load {workflow_name} ' \
                      'runconfig yaml {yaml_path} for validation.'
            logger.error(err_str)
            raise yamale.YamaleError(err_str) from yamale_err
    else:
        raise FileNotFoundError

    # validate yaml file taken from command line
    try:
        yamale.validate(schema, data)
    except yamale.YamaleError as yamale_err:
        err_str = f'Validation fail for {workflow_name} ' \
                  f'runconfig yaml {yaml_path}.'
        logger.error(err_str)
        raise yamale.YamaleError(err_str) from yamale_err

    # load default runconfig
    parser = YAML(typ='safe')
    default_cfg_path = f'{WORKFLOW_SCRIPTS_DIR}/defaults/{schema_name}.yaml'
    with open(default_cfg_path, 'r') as f_default:
        default_cfg = parser.load(f_default)

    with open(yaml_path, 'r') as f_yaml:
        user_cfg = parser.load(f_yaml)

    # Copy user-supplied configuration options into default runconfig
    _deep_update(default_cfg, user_cfg)
    # Validate YAML values under groups dict
    if 'groups' in default_cfg['runconfig'].keys():
        validate_group_dict(default_cfg['runconfig']['groups'])

    return default_cfg


def check_write_dir(dst_path: str):
    """Check if given directory is writeable; else raise error.
    Parameters
    ----------
    dst_path : str
        File path to directory for which to check writing permission
    """
    if not dst_path:
        dst_path = '.'

    # check if scratch path exists
    dst_path_ok = os.path.isdir(dst_path)

    if not dst_path_ok:
        try:
            os.makedirs(dst_path, exist_ok=True)
        except OSError:
            err_str = f"Unable to create {dst_path}"
            logger.error(err_str)
            raise OSError(err_str)

    # check if path writeable
    write_ok = os.access(dst_path, os.W_OK)
    if not write_ok:
        err_str = f"{dst_path} scratch directory lacks write permission."
        logger.error(err_str)
        raise PermissionError(err_str)


def check_file_path(file_path: str) -> None:
    """Check if file_path exist else raise an error.
    Parameters
    ----------
    file_path : str
        Path to file to be checked
    """
    if file_path.startswith('/vsis3/'):
        from dswx_sar.common._dswx_sar_util import check_gdal_raster_s3

        check_gdal_raster_s3(file_path, raise_error=True)

    elif file_path.startswith('s3://'):
        if not file_exists(file_path, profile="saml-pub"):
            raise FileNotFoundError(f"{file_path} not found (S3 head_object failed)")
        return

    elif not os.path.exists(file_path):
        raise FileNotFoundError(f"{file_path} not found")


def get_pol_rtc_hdf5(input_rtc, freq_group):
    """ convenience function to get polarization from RTC file path
    basename separates file name from directory in path string
    splitext removes the file extension from basename
    split('_')[-1] gets polarization

    Parameters
    __________
    input_rtc: list
        list of all RTC input files

    freq_group: list
        Frequency groups in the RTC inputs, e.g. A or B, or A and B

    Returns
    -------
    pols: list
        polarizations of data from input frequency group
    """
    path_pol = f'/science/LSAR/GCOV/grids/frequency{freq_group}/listOfPolarizations'

    with open_h5(input_rtc) as src:
        pols = src[path_pol][()]
        pols = [
            pol.decode('utf-8') if isinstance(pol, bytes) else str(pol)
            for pol in pols
        ]

    return pols


def get_freq_rtc_hdf5(input_rtc):
    """Read frequency groups for each of the input RTC files

    Parameters
    __________
    input_rtc: list
        list of all RTC input files

    Returns
    -------
    freq: list
        RTC input frequency group(s), A or B, or A and B
    """
    path_freq = f'/science/LSAR/identification/listOfFrequencies'

    with open_h5(input_rtc) as src_h5:
        freq_group_list = src_h5[path_freq][()]
        freq = [freq_group.decode('utf-8') for freq_group in freq_group_list]
    return freq

def get_x_spacing_rtc_hdf5(input_rtc, freq_group):
    """ convenience function to get the image postings from RTC file path
    Since x and y postings are equal, x posting is used

    Parameters
    __________
    input_rtc: list
        list of all RTC input files
    freq_group: str
        RTC input frequency group, A or B

    Returns
    -------
    res: float
        Data resolution with respect to input frequency group
    """
    x_posting = f'/science/LSAR/GCOV/grids/frequency{freq_group}/xCoordinateSpacing'

    with open_h5(input_rtc) as src:
        res = src[x_posting][()]

    return res

def check_rtc_frequency(input_h5_list):
    """Read Frequency group information from input RTC file(s)

    Parameters
    ----------
    input_h5_list : list of strings
        input RTC files in a list

    Returns
    -------
    freq_list: list
        List of frequency group(s) in each of the files
        e.g. A, B, or A and B
    flag_freq_equal: bool
        Flag that indicates whether the frequency groups are equal
        among input files
    """
    num_input_files = len(input_h5_list)

    # Handle the case when there is only one file
    if num_input_files == 1:
        freq_list = [get_freq_rtc_hdf5(input_h5_list[0])]
        return True, freq_list  # If only one file, frequencies are trivially equal
    else:
        freq_list = np.empty(num_input_files , dtype=object)

        for input_idx, input_h5 in enumerate(input_h5_list):
            freq_list[input_idx] = get_freq_rtc_hdf5(input_h5)

        for idx in range(num_input_files - 1):
            if freq_list[idx] == freq_list[idx + 1]:
                flag_freq_equal = True
            else:
                # Frequency groups between frames are different.
                flag_freq_equal = False
                break

    for freq_idx, freq_group in enumerate(freq_list):
        if all(item is None for item in freq_group):
            warnings.warn(f'Warning: All items in frequency sublist {freq_idx} are None')

    return flag_freq_equal, freq_list


def read_rtc_polarization(input_h5_list, freq_list):
    """Read polarizations from all frequency groups of all inputs

    Parameters
    ----------
    input_h5_list : list of strings
        input RTC files in a list
    freq_list: list
        List of frequency group(s) in each of the files
        e.g. A, B, or A and B

    Returns
    -------
    pol_list: list
       polarizations of all frequency groups from all inputs
    """
    num_input_files = len(input_h5_list)
    pol_list = np.empty((num_input_files, 2) , dtype=object)

    for input_idx, input_h5 in enumerate(input_h5_list):
        # Check to see if frequency group of an input file is empty
        if freq_list[input_idx]:
            for freq_idx, freq_group in enumerate(freq_list[input_idx]):
                pol_list[input_idx, freq_idx] = get_pol_rtc_hdf5(input_h5, freq_group)

    return pol_list


def get_rtc_spacing_list(input_h5_list, freq_list):
    """Find highest resolution of the input data from all frequency groups

    Parameters
    ----------
    input_h5_list : list of strings
        input RTC files in a list
    freq_list: list
        List of frequency group(s) in each of the files
        e.g. A, B, or A and B

    Returns
    -------
    res_list: list
        Input resolution of each frequency group of each input file

    res_highest: float
        Highest resolution of each input RTC
    """
    num_input_files = len(input_h5_list)
    res_list = np.empty((num_input_files, 2) , dtype=object)

    for input_idx, input_h5 in enumerate(input_h5_list):
        # Check to see if frequency group of an input file is empty
        if freq_list[input_idx]:
            for freq_idx, freq_group in enumerate(freq_list[input_idx]):
                res_list[input_idx, freq_idx] = \
                    get_x_spacing_rtc_hdf5(input_h5, freq_group)

    # Flatten the array and filter out None values
    res_list_valid = [item for item in res_list.flatten() if item is not None]
    res_highest = min(res_list_valid)

    return res_list, res_highest

def compare_rtc_polarization(pol_list):
    """Verify polarizations of all inputs from same the frequency group
    to see if they are of the same.

    Parameters
    ----------
    pol_list
        Input polarization list

    Returns
    -------
    flag_bw_freq_a_equal: bool
        Flag which indicates if polarziations of all inputs with respect
        to Frequency group A are equal.  True = Equal
    flag_bw_freq_b_equal: bool
        Flag which indicates if polarziations of all inputs with respect
        to Frequency group B are equal.  True = Equal
    """
    num_input_files = len(pol_list)

    pol_freq_a = pol_list[:, 0]
    pol_freq_b = pol_list[:, 1]

    pol_freq_a_first = pol_freq_a[0]
    pol_freq_b_first = pol_freq_b[0]

    flag_pol_freq_a_equal = True
    flag_pol_freq_b_equal = True

    # Compare Frequency A of all inputs
    for pol in pol_freq_a:
        if isinstance(pol_freq_a_first, list) and isinstance(pol, list):
            if sorted(pol_freq_a_first) != sorted(pol):
                flag_pol_freq_a_equal = False
                break
        elif pol_freq_a_first is None and pol is not None:
            flag_pol_freq_a_equal = False
            break
        elif pol_freq_a_first is None and pol is None:
            continue

    # Compare Frequency B of all inputs
    for pol in pol_freq_b:
        if isinstance(pol_freq_b_first, list) and isinstance(pol, list):
            if sorted(pol_freq_b_first) != sorted(pol):
                flag_pol_freq_b_equal = False
                break
        elif pol_freq_b_first is None and pol is not None:
            flag_pol_freq_b_equal = False
            break
        elif pol_freq_b_first is None and pol is None:
            continue

    return flag_pol_freq_a_equal, flag_pol_freq_b_equal

def compare_rtc_spacing(res_list):
    """Verify x dimension spacing of all inputs from the same frequency groups

    Parameters
    ----------
    res_list
        Input resolution list, including both frequency A and frequency B

    Returns
    -------
    res_freq_a_equal: bool
        Frequency A resolution equal flag
    res_freq_b_equal: bool
        Frequency B resolution equal flag
    """
    num_input_files = len(res_list)

    res_freq_a = res_list[:, 0]
    res_freq_b = res_list[:, 1]

    res_freq_a_first = res_freq_a[0]
    res_freq_b_first = res_freq_b[0]

    res_freq_a_equal = True
    res_freq_b_equal = True

    # Compare x spacing of frequency group A of all inputs
    for res in res_freq_a:
        if all(item is not None for item in res_freq_a):
            if len(set(res_freq_a)) != 1:
                res_freq_a_equal = False
        elif res_freq_a_first is None and res is not None:
            res_freq_a_equal = False
            break
        elif res_freq_a_first is None and res is None:
            continue

    # Compare x spacing of frequency group B of all inputs
    for res in res_freq_b:
        if all(item is not None for item in res_freq_b):
            if len(set(res_freq_b)) != 1:
                res_freq_b_equal = False
        elif res_freq_b_first is None and res is not None:
            res_freq_b_equal = False
            break
        elif res_freq_b_first is None and res is None:
            continue

    return res_freq_a_equal, res_freq_b_equal

def verify_nisar_mode(input_h5_list):
    """Determine the mode of processing for input RTC

    Parameters
    ----------
    input_h5_list : list of strings
        input RTC files in a list

    Returns
    -------
    flag_freq_equal: bool
        Flag that indicates whether the frequency groups are equal
        among input files
    flag_bw_freq_a_equal: bool
        Flag which indicates if polarziations of all inputs with respect
        to Frequency group A are equal.  True = Equal
    flag_bw_freq_b_equal: bool
        Flag which indicates if polarziations of all inputs with respect
        to Frequency group B are equal.  True = Equal
    freq_list: list
        List of frequency group(s) in each of the files
        e.g. A, B, or A and B
    res_freq_a_equal: bool
        Frequency A resolution equal flag
    res_freq_b_equal: bool
        Frequency B resolution equal flag
    nisar_uni_mode: bool
        If true, processing mode is nisar_uni_mode
        No additional processing such as resampling is required. Mosaic operation
        will follow.
    """
    # Extract Frequency Groups of input files
    flag_freq_equal, freq_list = check_rtc_frequency(input_h5_list)

    # Extract polarizations of each frequency group of the input files
    pol_list = read_rtc_polarization(input_h5_list, freq_list)

    # Compare polariztions of frequency groups among input files
    flag_pol_freq_a_equal, flag_pol_freq_b_equal = compare_rtc_polarization(pol_list)

    # Determine highest resolution in an RTC input
    res_list, res_highest = get_rtc_spacing_list(input_h5_list, freq_list)
    res_freq_a_equal, res_freq_b_equal = compare_rtc_spacing(res_list)

    # Determine NiSAR input RTC mode of operation
    if flag_freq_equal and flag_pol_freq_a_equal and flag_pol_freq_b_equal \
        and res_freq_a_equal and res_freq_b_equal:
        nisar_uni_mode = True
    else:
        nisar_uni_mode = False

    return [
        flag_freq_equal,
        flag_pol_freq_a_equal,
        flag_pol_freq_b_equal,
        freq_list,
        res_freq_a_equal,
        res_freq_b_equal,
        res_highest,
        nisar_uni_mode
    ]


def _find_polarization_from_data_dirs(valid_input_info):
    """
    Find available polarizations only from valid frequencies of each input file.

    Parameters
    ----------
    valid_input_info : list[dict]
        Each item must contain:
            - 'input_path': path to input file
            - 'valid_freqs': list of valid frequencies, e.g. ['A'], ['A', 'B']

    Returns
    -------
    found_pol : list
        Sorted unique list of polarizations found in valid frequencies only.
    """
    found_pol = set()

    for item in valid_input_info:
        input_path = item['input_path']
        valid_freqs = item['valid_freqs']

        for valid_freq in valid_freqs:
        # You need to replace this part with your actual HDF5/polarization reader
            pols_in_file = get_pol_rtc_hdf5(input_path, valid_freq)

            found_pol.update(pols_in_file)

    return sorted(found_pol)


def check_polarizations(pol_list, valid_input_info, DSWX_NI_PROC_POL_DICT):
    """
    Sort polarizations so that co-polarizations are preceded.
    Identify the common polarizations between the requested polarizations
    and the ones available in the valid frequencies of the input files.

    Parameters
    ----------
    pol_list : list
        Requested polarizations or keywords such as ['dual-pol'], ['co-pol'], etc.
    valid_input_info : list of dict
        Each item contains:
            - input_path: str
            - valid_freqs: list[str]
    DSWX_NI_PROC_POL_DICT : dict
        Dictionary capturing possible polarization scenarios.
        
    Returns
    -------
    co_pol_list : list
        Co-polarizations found in both request and valid input frequencies.
    cross_pol_list : list
        Cross-polarizations found in both request and valid input frequencies.
    sorted_pol_list : list
        All matched polarizations sorted with co-pols first.
    pol_mode : str or None
        Polarization mode inferred from sorted_pol_list.
    """
    if pol_list is None:
        pol_list = ['auto']
    elif isinstance(pol_list, str):
        pol_list = [pol_list]
    if ('dual-pol' in pol_list) or ('auto' in pol_list):
        proc_pol_list = ['VV', 'VH', 'HH', 'HV']
    elif 'co-pol' in pol_list:
        proc_pol_list = ['VV', 'HH']
    elif 'cross-pol' in pol_list:
        proc_pol_list = ['VH', 'HV']
    else:
        proc_pol_list = pol_list

    # Find polarization only from valid frequencies
    found_pol = _find_polarization_from_data_dirs(valid_input_info)

    # Find common polarizations between requested and available
    proc_pol_list = list(set(proc_pol_list) & set(found_pol))

    if not proc_pol_list:
        err_str = (
            f'No input files found with requested polarizations {pol_list} '
            f'in frequencies that satisfy mosaic_posting_thresh.'
        )
        logger.error(err_str)
        raise FileNotFoundError(err_str)

    def custom_sort(pol):
        if pol in DSWX_NI_PROC_POL_DICT['CO_POL']:
            return (0, pol)
        return (1, pol)

    sorted_pol_list = sorted(proc_pol_list, key=custom_sort)

    co_pol_list = []
    cross_pol_list = []
    for pol in sorted_pol_list:
        if pol in DSWX_NI_PROC_POL_DICT['CO_POL']:
            co_pol_list.append(pol)
        else:
            cross_pol_list.append(pol)

    # Preserve the polarization composition of each input frame.
    input_pol_sets = []

    for item in valid_input_info:
        input_path = item['input_path']
        valid_freqs = item['valid_freqs']

        frame_pols = set()

        for valid_freq in valid_freqs:
            frame_pols.update(
                get_pol_rtc_hdf5(input_path, valid_freq)
            )

        # Retain only polarizations selected for processing.
        frame_pols &= set(proc_pol_list)

        if frame_pols:
            input_pol_sets.append(frozenset(frame_pols))

    unique_input_pol_sets = set(input_pol_sets)

    qp_set = frozenset(DSWX_NI_POL_DICT['QP_POL'])
    dh_set = frozenset(DSWX_NI_POL_DICT['DH_POL'])
    dv_set = frozenset(DSWX_NI_POL_DICT['DV_POL'])
    sh_set = frozenset(DSWX_NI_POL_DICT['SH_POL'])
    sv_set = frozenset(DSWX_NI_POL_DICT['SV_POL'])

    pol_mode = None

    if unique_input_pol_sets == {qp_set}:
        # Every input frame is quad-pol.
        pol_mode = 'QP_POL'

    elif unique_input_pol_sets == {qp_set, dh_set}:
        # Collection contains quad-pol and horizontal dual-pol frames.
        pol_mode = 'MIX_QD_DUAL_H_POL'

    elif unique_input_pol_sets == {qp_set, dv_set}:
        # Collection contains quad-pol and vertical dual-pol frames.
        pol_mode = 'MIX_QD_DUAL_V_POL'

    elif unique_input_pol_sets == {dh_set, dv_set}:
        pol_mode = 'MIX_DUAL_H_DUAL_V_POL'

    elif unique_input_pol_sets == {sh_set, sv_set}:
        # Collection contains horizontal and vertical single-pol frames.
        pol_mode = 'MIX_SINGLE_POL'

    elif len(unique_input_pol_sets) == 1:
        # All frames have the same polarization configuration.
        only_pol_set = next(iter(unique_input_pol_sets))

        for pol_mode_name, pols_in_mode in DSWX_NI_POL_DICT.items():
            # Mixed modes cannot be identified from one uniform frame set.
            if pol_mode_name.startswith('MIX'):
                continue

            if only_pol_set == frozenset(pols_in_mode):
                pol_mode = pol_mode_name
                break

    logger.info(
        'Input polarization sets: '
        f'{[sorted(frame_set) for frame_set in input_pol_sets]}'
    )
    logger.info(f'Polarization mode: {pol_mode}')

    if pol_mode is None:
        logger.warning(
            'Unable to identify polarization mode from input frames.'
        )

    return co_pol_list, cross_pol_list, sorted_pol_list, pol_mode


def extract_bandwidth(input_dir_list):
    """
    This function extracts bandwidth of each frequency group of each input RTC.

    Parameters
    ----------
    input_dir_list : list
        List of the input RTC files.

    Returns
    -------
    bandwidth_list
        List of bandwidth from both frequency A and B of all input RTC files.
    """

    num_input_files = len(input_dir_list)
    freq_path_list = '/science/LSAR/identification/listOfFrequencies'
    bandwidth_list = np.zeros((num_input_files, 2), dtype=float)

    for input_idx, input_rtc in enumerate(input_dir_list):
        # Check if the file exists
        if not file_exists(input_rtc, profile="saml-pub"):
            raise FileNotFoundError(f"The file '{input_rtc}' does not exist or is not accessible.")

        with open_h5(input_rtc) as src_h5:
            freq_group_list = src_h5[freq_path_list][()]
            freq_group_list = [freq_group.decode('utf-8') for freq_group in freq_group_list]

            for freq_idx, freq_group in enumerate(freq_group_list):
                bw_path = f'/science/LSAR/GCOV/metadata/sourceData/swaths/frequency{freq_group}/rangeBandwidth'
                bandwidth = float(src_h5[bw_path][()])

                bandwidth_list[input_idx, freq_idx] = bandwidth

    return bandwidth_list


def validate_group_dict(group_cfg: dict) -> None:
    """Check and validate runconfig entries.
    Parameters
    ----------
    group_cfg : dict
        Dictionary storing runconfig options to validate
    """
    # Check 'dynamic_ancillary_file_groups' section of runconfig
    # Check that ancillary file exist and is GDAL-compatible
    dem_path = group_cfg['dynamic_ancillary_file_group']['dem_file']
    landcover_path = group_cfg[
                    'dynamic_ancillary_file_group']['worldcover_file']
    ref_water_path = group_cfg[
                    'dynamic_ancillary_file_group']['reference_water_file']
    hand_path = group_cfg[
                    'dynamic_ancillary_file_group']['hand_file']
    glad_path = group_cfg[
                    'dynamic_ancillary_file_group']['glad_classification_file']
    ancillary_file_paths = [dem_path, landcover_path,
                            ref_water_path, hand_path,
                            glad_path]

    for path in ancillary_file_paths:
        if path is not None:
            check_file_path(path)

    # Check 'product_group' section of runconfig.
    # Check that directories herein have writing permissions
    product_group = group_cfg['product_path_group']
    check_write_dir(product_group['sas_output_path'])
    check_write_dir(product_group['scratch_path'])

    static_ancillary_flag = group_cfg[
        'static_ancillary_file_group']['static_ancillary_inputs_flag']

    if static_ancillary_flag:
        mgrs_database_file = group_cfg[
            'static_ancillary_file_group']['mgrs_database_file']
        mgrs_collection_database_file = group_cfg[
            'static_ancillary_file_group']['mgrs_collection_database_file']

        if mgrs_database_file is None or mgrs_collection_database_file is None:
            err_str = f'Static ancillary data flag is {static_ancillary_flag}'\
                      f'but mgrs_database_file {mgrs_database_file} and ' \
                      f'mgrs_collection_database_file '\
                      f'{mgrs_collection_database_file}'
            logger.error(err_str)
            raise ValueError(err_str)

        check_file_path(mgrs_collection_database_file)
        check_file_path(mgrs_database_file)


@singledispatch
def wrap_namespace(ob):
    return ob


@wrap_namespace.register(dict)
def _wrap_dict(ob):
    return SimpleNamespace(**{key: wrap_namespace(val)
                              for key, val in ob.items()})


@wrap_namespace.register(list)
def _wrap_list(ob):
    return [wrap_namespace(val) for val in ob]


def unwrap_to_dict(sns: SimpleNamespace) -> dict:
    sns_as_dict = {}
    for key, val in sns.__dict__.items():
        if isinstance(val, SimpleNamespace):
            sns_as_dict[key] = unwrap_to_dict(val)
        else:
            sns_as_dict[key] = val

    return sns_as_dict


@dataclass
class RunConfig:
    '''dataclass containing DSWX runconfig'''
    # workflow name
    name: str
    # runconfig options converted from dict
    groups: SimpleNamespace
    # run config path
    run_config_path: str

    @classmethod
    def load_from_yaml(cls, yaml_path: str, workflow_name: str, args):
        """Initialize RunConfig class with options from given yaml file.
        Parameters
        ----------
        yaml_path : str
            Path to yaml file containing the options to load
        workflow_name: str
            Name of the workflow for which uploading default options
        """
        cfg = load_validate_yaml(yaml_path, workflow_name)

        # Ensure input_file_path list is always sorted, regardless of YAML order
        input_group = cfg['runconfig']['groups'].get('input_file_group', None)
        if input_group is not None and 'input_file_path' in input_group:
            input_group['input_file_path'] = sorted(input_group['input_file_path'])

        groups_cfg = cfg['runconfig']['groups']

        # Downstream GCOV readers must never receive a GUNW path. The mixed
        # YAML list is split once, including in standalone workflow commands.
        gcov_files, gunw_files, gunw_matches = split_inputs(
            input_group['input_file_path']
        )
        input_group['input_file_path'] = gcov_files
        input_group['gunw_file_path'] = gunw_files

        # Convert runconfig dict to SimpleNamespace
        sns = wrap_namespace(groups_cfg)
        product = sns.primary_executable.product_type
        sensor = product.split('_')[-1]
        ancillary = sns.dynamic_ancillary_file_group

        algorithm_cfg = load_validate_yaml(
            ancillary.algorithm_parameters,
            f'algorithm_parameter_{sensor.lower()}')

        coherence_cfg = algorithm_cfg['runconfig']['processing'][
            'gunw_coherence'
        ]
        if (
            coherence_cfg['fuzzy']['member_min']
            >= coherence_cfg['fuzzy']['member_max']
        ):
            raise ValueError(
                'gunw_coherence.fuzzy.member_min must be less than member_max.'
            )
        coherence_filter_options(wrap_namespace(coherence_cfg))
        iv_cfg = algorithm_cfg['runconfig']['processing'][
            'inundated_vegetation'
        ]
        if (
            iv_cfg.get('method') == 'backscatter_coherence_contrast'
            and not gunw_files
        ):
            logger.warning(
                'inundated_vegetation.method is '
                'backscatter_coherence_contrast '

                'but no GUNW input was given; falling back to dual_pol_ratio.'
            )

        # Check if input files have the requested polarizations and
        # sort the order of the polarizations.
        input_dir_list = \
            cfg['runconfig']['groups']['input_file_group']['input_file_path']

        # Check if all input data is valid and finer than threshold.
        # If some of GCOVs has coarser resolution, those will be removed.
        (
            flag_freq_equal,
            flag_pol_freq_a_equal,
            flag_pol_freq_b_equal,
            freq_list,
            res_freq_a_equal,
            res_freq_b_equal,
            res_highest,
            nisar_uni_mode
        ) = verify_nisar_mode(input_dir_list)
        # Determine highest resolution in an RTC input
        res_list, res_highest = get_rtc_spacing_list(input_dir_list, freq_list)

        mosaic_posting_thresh = algorithm_cfg[
                'runconfig']['processing']['mosaic']['mosaic_posting_thresh']

        # Keep both valid file list and valid frequencies per file
        # Generate valid data paths
        valid_input_info = []
        new_input_list = []

        for input_idx, input_rtc in enumerate(input_dir_list):
            valid_freqs = []

            for freq_idx, freq_group in enumerate(freq_list[input_idx]):
                res_value = res_list[input_idx][freq_idx]
                if res_value is not None and res_value <= mosaic_posting_thresh:
                    valid_freqs.append(freq_group)

            if valid_freqs:
                new_input_list.append(input_rtc)
                valid_input_info.append({
                    'input_path': input_rtc,
                    'valid_freqs': valid_freqs
                })

        if len(new_input_list) != len(input_dir_list):
            logger.info("Invalid input GCOV found. The input list will change from")
            logger.info(f"{input_dir_list}")
            logger.info("to")
            logger.info(f"{new_input_list}")
            input_dir_list = new_input_list

        if not new_input_list:
            raise ValueError(
                'No GCOV frequencies satisfy mosaic_posting_thresh.'
            )

        # Validate against the retained GCOV frames as well. A GUNW matching
        # only a discarded coarse-resolution frame is not usable evidence.
        retained = set(input_dir_list)
        gunw_matches = {
            path: [gcov for gcov in matches if gcov in retained]
            for path, matches in gunw_matches.items()
        }
        if any(not matches for matches in gunw_matches.values()):
            raise ValueError(
                'GUNW has no matching GCOV after mosaic_posting_thresh '
                'filtering.'

            )
        sns.input_file_group.input_file_path = input_dir_list
        sns.input_file_group._gunw_matches = gunw_matches
        sns.input_file_group._gunw_match_paths = tuple(
            sorted(set(input_dir_list + gunw_files))
        )

        requested_pol = algorithm_cfg[
            'runconfig']['processing']['polarizations']

        DSWX_NI_PROC_POL_DICT = DSWX_NI_SINGLE_FRAME_POL_DICT
        co_pol, cross_pol, pol_list, pol_mode = check_polarizations(
            requested_pol, valid_input_info, DSWX_NI_PROC_POL_DICT)

        # update the polarizations
        algorithm_cfg['runconfig']['processing']['polarizations'] = pol_list
        algorithm_cfg[
            'runconfig']['processing']['copol'] = co_pol if co_pol else None
        algorithm_cfg[
            'runconfig']['processing'][
                'crosspol'] = cross_pol if cross_pol else None
        algorithm_cfg[
            'runconfig']['processing']['polarization_mode'] = pol_mode

        # Determine NISAR input RTC mode of operation
        (
            flag_freq_equal,
            flag_pol_freq_a_equal,
            flag_pol_freq_b_equal,
            freq_list,
            res_freq_a_equal,
            res_freq_b_equal,
            res_highest,
            nisar_uni_mode
        ) = verify_nisar_mode(input_dir_list)

        # Update NiSAR processing mode
        algorithm_cfg[
            'runconfig']['processing']['nisar_uni_mode'] = nisar_uni_mode

        # Determine highest resolution in an RTC input
        res_list, res_highest = get_rtc_spacing_list(input_dir_list, freq_list)

        resamp_required = algorithm_cfg[
                'runconfig']['processing']['mosaic']['resamp_required']
        # If more than two GCOVs have different spacing, then we resample one of them
        # to match the spacing with highest one
        if not nisar_uni_mode and not resamp_required:

            algorithm_cfg[
                'runconfig']['processing']['mosaic']['resamp_out_res'] = res_highest

        algorithm_sns = wrap_namespace(
            algorithm_cfg['runconfig']['processing'])
        sns.processing = algorithm_sns
        processing_group = sns.processing

        debug_mode = processing_group.debug_mode

        if args.debug_mode and not debug_mode:
            logger.warning(
                f'command line visualization "Debug mode {args.debug_mode}"'
                f' has precedence over runconfig visualization "{debug_mode}"')
            sns.processing.debug_mode = args.debug_mode

        log_file = sns.log_file
        if args.log_file is not None:
            logger.warning(
                f'command line log file "{args.log_file}"'
                f' has precedence over runconfig log file "{log_file}"')
            sns.log_file = args.log_file

        return cls(cfg['runconfig']['name'], sns, yaml_path)

    @property
    def input_file_path(self):
        return self.groups.input_file_group.input_file_path

    @property
    def dem(self) -> str:
        return self.groups.dynamic_ancillary_file_group.dem_file

    @property
    def dem_description(self) -> str:
        return self.groups.dynamic_ancillary_file_group.dem_description

    @property
    def polarizations(self):
        return self.groups.processing.polarizations

    @property
    def product_path(self):
        return self.groups.product_group.product_path

    @property
    def product_id(self):
        return self.groups.product_group.product_id

    @property
    def scratch_path(self):
        return self.groups.product_group.scratch_path

    def as_dict(self):
        ''' Convert self to dict for write to YAML/JSON
        Unable to dataclasses.asdict() because isce3 objects can not be pickled
        '''
        self_as_dict = {}
        for key, val in self.__dict__.items():
            if key == 'groups':
                val = unwrap_to_dict(val)

            self_as_dict[key] = val
        return self_as_dict

    def to_yaml(self):
        self_as_dict = self.as_dict()
        yaml = YAML(typ='safe')
        yaml.dump(self_as_dict, sys.stdout, indent=4)
