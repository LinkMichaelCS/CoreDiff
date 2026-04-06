import os
import os.path as osp
from glob import glob
from torch.utils.data import Dataset
import numpy as np
import torch
from functools import partial
import torch.nn.functional as F


class CTDataset(Dataset):
    def __init__(self, dataset, mode, test_id=9, dose=5, context=True,
                 data_root=None, patient_ids_override=None):
        self.mode = mode
        self.context = context

        # basic_template.py passes dataset="train" as a kwarg which overrides
        # the partial preset — remap it to the actual dataset name
        if dataset == "train":
            dataset = "mayo_2020"

        print(dataset)

        if dataset in ['mayo_2016_sim', 'mayo_2016']:
            if data_root is None:
                if dataset == 'mayo_2016_sim':
                    data_root = './data_preprocess/gen_data/mayo_2016_sim_npy'
                elif dataset == 'mayo_2016':
                    data_root = './data_preprocess/gen_data/mayo_2016_npy'

            if patient_ids_override is not None:
                patient_ids = []
                for p in patient_ids_override:
                    if isinstance(p, str):
                        p = p.strip()
                        if p.upper().startswith('L'):
                            p = p[1:]
                    patient_ids.append(int(p))
                print('mayo_2016 override: using {} patients from provided list'.format(len(patient_ids)))
            else:
                patient_ids = [67, 96, 109, 143, 192, 286, 291, 310, 333, 506]
                if mode == 'train':
                    patient_ids.pop(test_id)
                elif mode == 'test':
                    patient_ids = patient_ids[test_id:test_id + 1]

            patient_lists = []
            for ind, id in enumerate(patient_ids):
                patient_list = sorted(glob(osp.join(data_root, ('L{:03d}_target_'.format(id) + '*_img.npy'))))
                patient_lists = patient_lists + patient_list[1:len(patient_list) - 1]
            base_target = patient_lists

            patient_lists = []
            for ind, id in enumerate(patient_ids):
                patient_list = sorted(glob(osp.join(data_root, ('L{:03d}_{}_'.format(id, dose) + '*_img.npy'))))
                if context:
                    cat_patient_list = []
                    for i in range(1, len(patient_list) - 1):
                        patient_path = ''
                        for j in range(-1, 2):
                            patient_path = patient_path + '~' + patient_list[i + j]
                        cat_patient_list.append(patient_path)
                    patient_lists = patient_lists + cat_patient_list
                else:
                    patient_list = patient_list[1:len(patient_list) - 1]
                    patient_lists = patient_lists + patient_list
            base_input = patient_lists

        elif dataset == 'mayo_2020':
            if data_root is None:
                data_root = './data_preprocess/gen_data/mayo_2020_npy'

            # Build full patient list from whatever is present in data_root,
            # filtered by dose prefix (C### = 10%, L### = 25%)
            # If dose is specified, restrict to that subset; if None, use all.
            if dose == 10:
                # Chest patients only
                all_ids = sorted(set(
                    osp.basename(f).split('_')[0]
                    for f in glob(osp.join(data_root, 'C*_target_*_img.npy'))
                ))
            elif dose == 25:
                # Liver patients only
                all_ids = sorted(set(
                    osp.basename(f).split('_')[0]
                    for f in glob(osp.join(data_root, 'L*_target_*_img.npy'))
                ))
            else:
                # Use all patients (both chest and liver)
                all_ids = sorted(set(
                    osp.basename(f).split('_')[0]
                    for f in glob(osp.join(data_root, '*_target_*_img.npy'))
                ))

            print(f'mayo_2020: found {len(all_ids)} patients for dose={dose}')

            if patient_ids_override is not None:
                patient_ids = [str(p) for p in patient_ids_override]
                missing = [p for p in patient_ids if p not in all_ids]
                if missing:
                    print('WARNING: {} patients from override not found: {}'.format(len(missing), missing[:5]))
                patient_ids = [p for p in patient_ids if p in all_ids]
            else:
                # Train/test split: use test_id as the held-out patient index
                if mode == 'train':
                    if test_id is not None:
                        patient_ids = [p for i, p in enumerate(all_ids) if i != test_id]
                    else:
                        patient_ids = all_ids
                elif mode == 'test':
                    if test_id is not None:
                        patient_ids = [all_ids[test_id]]
                    else:
                        patient_ids = all_ids

            print(f'mayo_2020 {mode}: using {len(patient_ids)} patients')

            # Build target (full dose) list
            patient_lists = []
            for ind, id in enumerate(patient_ids):
                patient_list = sorted(glob(osp.join(data_root, (id + '_target_' + '*_img.npy'))))
                patient_lists = patient_lists + patient_list[1:len(patient_list) - 1]
            base_target = patient_lists

            # Build input (low dose) list, with optional context (adjacent slices)
            patient_lists = []
            for ind, id in enumerate(patient_ids):
                # Determine dose label for this patient
                if id.startswith('C'):
                    dose_label = 10
                elif id.startswith('L'):
                    dose_label = 25
                else:
                    dose_label = dose  # fallback

                patient_list = sorted(glob(osp.join(data_root, (id + '_{}_'.format(dose_label) + '*_img.npy'))))
                if context:
                    cat_patient_list = []
                    for i in range(1, len(patient_list) - 1):
                        patient_path = ''
                        for j in range(-1, 2):
                            patient_path = patient_path + '~' + patient_list[i + j]
                        cat_patient_list.append(patient_path)
                    patient_lists = patient_lists + cat_patient_list
                else:
                    patient_list = patient_list[1:len(patient_list) - 1]
                    patient_lists = patient_lists + patient_list
            base_input = patient_lists

        elif dataset == 'piglet':
            if data_root is None:
                data_root = './data_preprocess/gen_data/piglet_npy'

            patient_list = sorted(glob(osp.join(data_root, 'piglet_target_' + '*_img.npy')))
            base_target = patient_list[1:len(patient_list) - 1]

            patient_list = sorted(glob(osp.join(data_root, 'piglet_{}_'.format(dose) + '*_img.npy')))
            if context:
                cat_patient_list = []
                for i in range(1, len(patient_list) - 1):
                    patient_path = ''
                    for j in range(-1, 2):
                        patient_path = patient_path + '~' + patient_list[i + j]
                    cat_patient_list.append(patient_path)
                    base_input = cat_patient_list
            else:
                patient_list = patient_list[1:len(patient_list) - 1]
                base_input = patient_list

        elif dataset == 'phantom':
            if data_root is None:
                data_root = './data_preprocess/gen_data/xnat_npy'

            patient_list = sorted(glob(osp.join(data_root, 'xnat_target' + '*_img.npy')))[9:21]
            base_target = patient_list[1:len(patient_list) - 1]

            patient_list = sorted(glob(osp.join(data_root, 'xnat_{:0>3d}_'.format(dose) + '*_img.npy')))[9:21]
            if context:
                cat_patient_list = []
                for i in range(1, len(patient_list) - 1):
                    patient_path = ''
                    for j in range(-1, 2):
                        patient_path = patient_path + '~' + patient_list[i + j]
                    cat_patient_list.append(patient_path)
                    base_input = cat_patient_list
            else:
                patient_list = patient_list[1:len(patient_list) - 1]
                base_input = patient_list

        self.input = base_input
        self.target = base_target
        print(len(self.input))
        print(len(self.target))

    def __getitem__(self, index):
        input, target = self.input[index], self.target[index]

        if self.context:
            input = input.split('~')
            inputs = []
            for i in range(1, len(input)):
                inputs.append(np.load(input[i])[np.newaxis, ...].astype(np.float32))
            input = np.concatenate(inputs, axis=0)  # (3, 512, 512)
        else:
            input = np.load(input)[np.newaxis, ...].astype(np.float32)  # (1, 512, 512)
        target = np.load(target)[np.newaxis, ...].astype(np.float32)  # (1, 512, 512)
        input = self.normalize_(input)
        target = self.normalize_(target)

        return input, target

    def __len__(self):
        return len(self.target)

    def normalize_(self, img, MIN_B=-1024, MAX_B=3072):
        img = img - 1024
        img[img < MIN_B] = MIN_B
        img[img > MAX_B] = MAX_B
        img = (img - MIN_B) / (MAX_B - MIN_B)
        return img


# data_root for mayo_2020 is passed at runtime via --data_path
DATA_ROOT_2020 = '/home/ad.msoe.edu/linkm/UGR/CoreDiff_data/'

dataset_dict = {
    # Original datasets (unchanged)
    'mayo_2016_sim': partial(CTDataset, dataset='mayo_2016_sim', mode='test', test_id=9, dose=5, context=True),
    'mayo_2016':     partial(CTDataset, dataset='mayo_2016',     mode='test', test_id=9, dose=25, context=True),
    'piglet':        partial(CTDataset, dataset='piglet',        mode='test', test_id=None, dose=None, context=True),
    'phantom':       partial(CTDataset, dataset='phantom',       mode='test', test_id=None, dose=108, context=True),

    # Mayo 2020 — train on all patients, hold out index 0 for validation
    # dose=None means use both chest (10%) and liver (25%) patients together
    'train':     partial(CTDataset, dataset='mayo_2020', mode='train', test_id=0, dose=None, context=True, data_root=DATA_ROOT_2020),
    'mayo_2020': partial(CTDataset, dataset='mayo_2020', mode='test',  test_id=0, dose=None, context=True, data_root=DATA_ROOT_2020),
}