import io
import copy
import os
import sys
import time
import torch
import numpy as np
from collections import OrderedDict
from rapidfuzz.distance import Levenshtein
from tqdm import tqdm
from PIL import Image

__dir__ = os.path.dirname(os.path.abspath(__file__))
sys.path.append(__dir__)
sys.path.insert(0, os.path.abspath(os.path.join(__dir__, '..')))

from tools.data import build_dataloader  
from tools.engine.config import Config  
from tools.engine.trainer import Trainer  
from tools.utility import ArgsParser  
from tools.eval_efficiency_utils import (
    finalize_efficiency_stats,
    init_efficiency_stats,
    maybe_profile_first_batch,
    merge_efficiency_stats,
    print_efficiency_summary,
    replace_gtc_decoder_with_gtc_only,
    split_batch_tensors,
    sync_device,
    update_efficiency_stats,
)

S_WEIGHT = np.array([0.496, 0.176, 0.021, 0.068, 0.008, 0.133, 0.042, 0.011, 0.002, 0.026, 0.004, 0.013], dtype=np.float32)

def replace_punctuation(text: str) -> str:
    """将常见中文标点替换为英文标点，保持与参考脚本一致。"""
    if text is None:
        return ''
    # 中文到英文的简单映射
    mapping = {
        r'，': r',', 
        r'。': r'.',
        r'！': r'!', 
        r'？': r'?', 
        r'；': r';', 
        r'：': r':',
        r'“': r'"', 
        r'”': r'"', 
        r'‘': r"'", 
        r'’': r"'",
    }
    for k, v in mapping.items():
        text = text.replace(k, v)
    return text


def to_png_bytes(img_array):
    """Convert a raw/model-input image to PNG bytes."""
    if img_array is None:
        return None

    if torch.is_tensor(img_array):
        img_array = img_array.detach().cpu().numpy()
    arr = np.array(img_array)
    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    arr = np.squeeze(arr)

    if arr.size == 0:
        raise ValueError('Cannot convert an empty image array to PNG.')
    if arr.ndim not in (2, 3):
        raise ValueError(f'Expected a 2D/3D image array, got shape {arr.shape}.')

    # RecTVResize normalizes model inputs to [-1, 1]. Raw images are uint8.
    if arr.min() < 0:
        arr = (arr + 1.0) * 127.5
    elif arr.max() <= 1.0 + 1e-3:
        arr = arr * 255.0
    arr = np.clip(arr, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    data = buf.getvalue()
    buf.close()
    return data


def get_eval_keep_keys(config):
    """Return Eval KeepKeys in the same order as fields in each batch."""
    transforms = config.get('Eval', {}).get('dataset', {}).get('transforms', [])
    for transform in transforms:
        if 'KeepKeys' in transform:
            return transform['KeepKeys'].get('keep_keys', [])
    return []


def get_raw_images_from_batch(batch, keep_keys):
    """Read image_raw by its configured key instead of a hard-coded index."""
    if 'image_raw' not in keep_keys:
        return None
    raw_index = keep_keys.index('image_raw')
    if raw_index >= len(batch):
        return None
    raw_images = batch[raw_index]
    if torch.is_tensor(raw_images):
        raw_images = raw_images.detach().cpu().numpy()
    return raw_images


def split_model_batch(batch, device, keep_keys, max_tensor_items=5):
    """Split only model fields, never including the appended raw-image field."""
    raw_index = keep_keys.index('image_raw') if 'image_raw' in keep_keys else len(batch)
    tensor_limit = min(max_tensor_items, raw_index)
    return split_batch_tensors(
        batch,
        device,
        max_tensor_items=tensor_limit,
    )


def append_image_bytes(image_bytes, sample_img, img_name, logger):
    """Encode one image and keep row alignment when conversion fails."""
    try:
        data = to_png_bytes(sample_img)
        if data is None:
            raise ValueError('raw image is missing')
        image_bytes.append(data)
    except Exception as image_err:
        logger.warning(f'Failed to encode image {img_name}: {image_err}')
        image_bytes.append(None)


def get_default_xlsx_path(output_dir, infer_branch):
    """Build <model>_eval_bnu_zh_<ssm|pph>.xlsx under output_dir."""
    normalized_output_dir = os.path.normpath(output_dir)
    model_name = os.path.basename(normalized_output_dir) or 'model'
    filename = f'{model_name}_eval_bnu_zh_{infer_branch}.xlsx'
    return os.path.join(normalized_output_dir, filename)



def parse_args():
    parser = ArgsParser()
    parser.add_argument(
        '--infer_branch',
        type=str,
        default='ssm',
        choices=['ssm', 'pph'],
        help='Inference branch for GTCDecoder.',
    )
    parser.add_argument(
        '--save_pred_xlsx',
        type=str,
        default=None,
        help=(
            'Path to save prediction XLSX. Default: '
            '<output_dir>/<model_name>_eval_bnu_zh_<ssm|pph>.xlsx'
        ),
    )
    args = parser.parse_args()
    return args


def prepare_cfg(cfg, infer_branch='ssm'):
    # Align with eval_rec_all_ch tweaks
    if cfg.cfg['Global']['output_dir'][-1] == '/':
        cfg.cfg['Global']['output_dir'] = cfg.cfg['Global']['output_dir'][:-1]
    if cfg.cfg['Global']['pretrained_model'] is None:
        cfg.cfg['Global']['pretrained_model'] = cfg.cfg['Global']['output_dir'] + '/best.pth'
    cfg.cfg['Global']['use_amp'] = False
    # cfg.cfg['PostProcess']['with_ratio'] = True
    # cfg.cfg['Metric']['with_ratio'] = True
    cfg.cfg['Metric']['max_len'] = 60
    cfg.cfg['Metric']['max_ratio'] = 12

    eval_transforms = cfg.cfg['Eval']['dataset']['transforms']
    keep_keys = get_eval_keep_keys(cfg.cfg)
    if not keep_keys:
        raise ValueError('Eval transforms must contain KeepKeys to export images.')
    if 'real_ratio' not in keep_keys:
        keep_keys.append('real_ratio')

    # Save the decoded image before resize/normalization, then use a collator
    # that can keep variable-size original images out of model tensor inputs.
    if not any('SaveRawImageBytes' in transform for transform in eval_transforms):
        insert_idx = 0
        for idx, transform in enumerate(eval_transforms):
            if 'DecodeImagePIL' in transform or 'DecodeImage' in transform:
                insert_idx = idx + 1
                break
        eval_transforms.insert(
            insert_idx,
            {
                'SaveRawImageBytes': {
                    'dst_key': 'image_raw',
                    'src_key': 'image',
                }
            },
        )
    cfg.cfg['Eval'].setdefault('loader', {})
    cfg.cfg['Eval']['loader']['collate_fn'] = 'RecWithRawCollator'
    if 'image_raw' not in keep_keys:
        keep_keys.append('image_raw')

    decoder_name = cfg.cfg.get('Architecture', {}).get('Decoder', {}).get('name')
    post_name = cfg.cfg.get('PostProcess', {}).get('name')
    if decoder_name == 'GTCDecoder' and infer_branch == 'pph':
        cfg.cfg['Architecture']['Decoder']['infer_gtc'] = False
        if post_name == 'GTCLabelDecode':
            cfg.cfg['PostProcess'] = {
                'name': 'CTCLabelDecode',
                'character_dict_path': cfg.cfg['Global']['character_dict_path'],
                'use_space_char': cfg.cfg['Global']['use_space_char'],
            }
        if cfg.cfg.get('Metric', {}).get('name') == 'RecGTCMetric':
            cfg.cfg['Metric']['name'] = 'RecMetric'
            cfg.cfg['Metric']['main_indicator'] = 'acc'
    elif infer_branch == 'ssm':
        if decoder_name == 'GTCDecoder':
            cfg.cfg['Architecture']['Decoder']['infer_gtc'] = True
        if post_name == 'GTCLabelDecode':
            cfg.cfg['PostProcess']['only_gtc'] = True
    # 不引入非张量键，避免 to(device) 失败；img_name 以索引生成
    return cfg


def select_postprocess_batch(post_process, batch_numpy):
    if post_process.__class__.__name__ == 'CTCLabelDecode' and len(batch_numpy) >= 5:
        return [None] + batch_numpy[-2:]
    return batch_numpy


def dump_predictions(trainer, datadir, output_log, dataset_name, image_bytes, infer_branch='ssm'):
    config_each = trainer.cfg.copy()
    if 'RatioDataSet' in config_each['Eval']['dataset']['name']:
        config_each['Eval']['dataset']['data_dir_list'] = [datadir]
    else:
        config_each['Eval']['dataset']['data_dir'] = datadir
    valid_dataloader = build_dataloader(config_each, 'Eval', trainer.logger)
    trainer.logger.info(f'{datadir} valid dataloader has {len(valid_dataloader)} iters')

    model = trainer.model
    device = trainer.device
    post_process = trainer.post_process_class
    use_gtc_decode = trainer.cfg.get('PostProcess', {}).get('name') == 'GTCLabelDecode'
    keep_keys = get_eval_keep_keys(config_each)
    model.eval()
    num = 0
    true_num = 0
    ned_list = []
    with torch.no_grad():
        pbar = tqdm(total=len(valid_dataloader), desc=f'eval {dataset_name}', position=0, leave=True)
        sample_offset = 0
        for batch_idx, batch in enumerate(valid_dataloader):
            batch_tensor, batch_numpy = split_model_batch(
                batch, device, keep_keys, max_tensor_items=5)
            raw_images = get_raw_images_from_batch(batch, keep_keys)
            preds = model(batch_tensor[0], data=batch_tensor[1:])
            post_result = post_process(preds, batch_numpy)

            selected_result = post_result
            if use_gtc_decode and isinstance(post_result, list) and len(post_result) == 2:
                # GTCLabelDecode returns [gtc_result, ctc_result]
                selected_result = post_result[0] if infer_branch == 'ssm' else post_result[1]

            if isinstance(selected_result, tuple):
                texts, gts = selected_result
            else:
                texts, gts = selected_result, None

            for i, (txt, prob) in enumerate(texts):
                gt_text = ''
                if gts is not None and i < len(gts):
                    # gts elements are (text, prob)
                    gt_text = gts[i][0]
                # 标点标准化后再计算 NED
                txt_norm = replace_punctuation(txt)
                gt_norm = replace_punctuation(gt_text)
                ned = 1 - Levenshtein.normalized_distance(txt_norm, gt_norm) if gt_norm is not None else 0.0
                ned_list.append(ned)
                num += 1
                if int(ned) == 1:
                    true_num += 1
                # 输出格式对齐：img_name, type, label, pred, NED
                img_name = f"{dataset_name}_{sample_offset + i}"
                output_log['img_name'].append(img_name)
                output_log['type'].append(dataset_name)
                output_log['label'].append(gt_norm)
                output_log['pred'].append(txt_norm)
                output_log['NED'].append(float(ned))
                sample_img = raw_images[i] if raw_images is not None else None
                append_image_bytes(
                    image_bytes, sample_img, img_name, trainer.logger)
            sample_offset += len(texts)
            pbar.update(1)
        pbar.close()
    model.train()
    pnacc = true_num / num if num else 0.0
    ned_mean = float(np.mean(ned_list)) if ned_list else 0.0
    return pnacc, ned_mean, num


def dump_predictions_with_efficiency(trainer, datadir, output_log, dataset_name, image_bytes, infer_branch='ssm'):
    config_each = copy.deepcopy(trainer.cfg)
    if 'RatioDataSet' in config_each['Eval']['dataset']['name']:
        config_each['Eval']['dataset']['data_dir_list'] = [datadir]
    else:
        config_each['Eval']['dataset']['data_dir'] = datadir
    valid_dataloader = build_dataloader(config_each, 'Eval', trainer.logger)
    trainer.logger.info(f'{datadir} valid dataloader has {len(valid_dataloader)} iters')

    model = trainer.model
    device = trainer.device
    post_process = trainer.post_process_class
    use_gtc_decode = trainer.cfg.get('PostProcess', {}).get('name') == 'GTCLabelDecode'
    keep_keys = get_eval_keep_keys(config_each)
    model.eval()
    num = 0
    true_num = 0
    ned_list = []
    eff_stats = init_efficiency_stats(
        dataset_name=dataset_name,
        num_batches=len(valid_dataloader),
        cfg_batch_size=config_each['Eval']['loader'].get('batch_size_per_card', None),
        model=model,
    )

    with torch.no_grad():
        pbar = tqdm(total=len(valid_dataloader), desc=f'eval {dataset_name}', position=0, leave=True)
        sample_offset = 0
        prev_loop_end = time.perf_counter()
        data_iter = iter(valid_dataloader)
        for _batch_idx in range(len(valid_dataloader)):
            t_fetch_start = prev_loop_end
            batch = next(data_iter)
            t_fetch_end = time.perf_counter()

            t_prep_start = time.perf_counter()
            batch_tensor, batch_numpy = split_model_batch(
                batch, device, keep_keys, max_tensor_items=5)
            raw_images = get_raw_images_from_batch(batch, keep_keys)
            t_prep_end = time.perf_counter()

            maybe_profile_first_batch(eff_stats, model, batch_tensor, device)
            sync_device(device)
            t_model_start = time.perf_counter()
            preds = model(batch_tensor[0], data=batch_tensor[1:])
            sync_device(device)
            t_model_end = time.perf_counter()

            post_result = post_process(preds, select_postprocess_batch(post_process, batch_numpy))
            selected_result = post_result
            if use_gtc_decode and isinstance(post_result, list) and len(post_result) == 2:
                selected_result = post_result[0] if infer_branch == 'ssm' else post_result[1]

            if isinstance(selected_result, tuple):
                texts, gts = selected_result
            else:
                texts, gts = selected_result, None

            sample_records = []
            for i, (txt, prob) in enumerate(texts):
                gt_text = ''
                if gts is not None and i < len(gts):
                    gt_text = gts[i][0]
                txt_norm = replace_punctuation(txt)
                gt_norm = replace_punctuation(gt_text)
                ned = 1 - Levenshtein.normalized_distance(txt_norm, gt_norm) if gt_norm is not None else 0.0
                ned_list.append(ned)
                num += 1
                if int(ned) == 1:
                    true_num += 1
                sample_records.append({
                    'img_name': f'{dataset_name}_{sample_offset + i}',
                    'type': dataset_name,
                    'label': gt_norm,
                    'pred': txt_norm,
                    'NED': float(ned),
                    'sample_img': raw_images[i] if raw_images is not None else None,
                })
            t_post_end = time.perf_counter()

            for record in sample_records:
                output_log['img_name'].append(record['img_name'])
                output_log['type'].append(record['type'])
                output_log['label'].append(record['label'])
                output_log['pred'].append(record['pred'])
                output_log['NED'].append(record['NED'])
                append_image_bytes(
                    image_bytes,
                    record['sample_img'],
                    record['img_name'],
                    trainer.logger,
                )
            t_dump_end = time.perf_counter()

            update_efficiency_stats(
                eff_stats,
                num_samples=len(sample_records),
                data_time=(t_fetch_end - t_fetch_start) + (t_prep_end - t_prep_start),
                model_time=t_model_end - t_model_start,
                post_time=t_post_end - t_model_end,
                dump_time=t_dump_end - t_post_end,
            )
            sample_offset += len(texts)
            pbar.update(1)
            prev_loop_end = t_dump_end
        pbar.close()

    model.train()
    pnacc = true_num / num if num else 0.0
    ned_mean = float(np.mean(ned_list)) if ned_list else 0.0
    return pnacc, ned_mean, num, eff_stats


def main():
    FLAGS = parse_args()
    cfg = Config(FLAGS.config)
    FLAGS = vars(FLAGS)
    infer_branch = FLAGS.get('infer_branch', 'ssm')
    opt = FLAGS.pop('opt')
    cfg.merge_dict(FLAGS)
    cfg.merge_dict(opt)
    cfg = prepare_cfg(cfg, infer_branch=infer_branch)

    save_pred_xlsx = FLAGS.get('save_pred_xlsx')
    if save_pred_xlsx is None:
        save_pred_xlsx = get_default_xlsx_path(
            cfg.cfg['Global']['output_dir'], infer_branch)
    save_dir = os.path.dirname(save_pred_xlsx)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    trainer = Trainer(cfg, mode='eval')
    if infer_branch == 'ssm' and replace_gtc_decoder_with_gtc_only(trainer.model):
        trainer.logger.info('Use GTC-only decoder for AR/SSM FPS evaluation.')
    trainer.logger.info(f'Inference branch: {infer_branch}')
    trainer.logger.info(f'Prediction XLSX: {save_pred_xlsx}')

    data_dirs_list = []
    if cfg.cfg['Eval']['dataset'].get('data_dir_list', None):
        data_dirs_list = [cfg.cfg['Eval']['dataset']['data_dir_list']]
    else:
        data_dir_single = cfg.cfg['Eval']['dataset'].get('data_dir', None)
        if data_dir_single:
            data_dirs_list = [[data_dir_single]]

    data_dirs_list = [[
        r'/a800data01/lirunrui/origin_datasets/bnu_zh_benchmark_lmdb/common_0',
        r'/a800data01/lirunrui/origin_datasets/bnu_zh_benchmark_lmdb/LongText_1',
        r'/a800data01/lirunrui/origin_datasets/bnu_zh_benchmark_lmdb/UltraLongText_2',
        r'/a800data01/lirunrui/origin_datasets/bnu_zh_benchmark_lmdb/illegibleText_3',
        r'/a800data01/lirunrui/origin_datasets/bnu_zh_benchmark_lmdb/wrongText_4',
        r'/a800data01/lirunrui/origin_datasets/bnu_zh_benchmark_lmdb/heavilyStrickenthrough_5',
        r'/a800data01/lirunrui/origin_datasets/bnu_zh_benchmark_lmdb/lightlyStrickenthrough_6',
        r'/a800data01/lirunrui/origin_datasets/bnu_zh_benchmark_lmdb/textInsertion_7',
        r'/a800data01/lirunrui/origin_datasets/bnu_zh_benchmark_lmdb/textInversion_8',
        r'/a800data01/lirunrui/origin_datasets/bnu_zh_benchmark_lmdb/textReplacement_9',
        r'/a800data01/lirunrui/origin_datasets/bnu_zh_benchmark_lmdb/tailSupply_10',
        r'/a800data01/lirunrui/origin_datasets/bnu_zh_benchmark_lmdb/complexText_11',
    ]]
    output_log = OrderedDict([
        ('img_name', []),
        ('type', []),
        ('label', []),
        ('pred', []),
        ('NED', []),
    ])
    image_bytes = []
    every_PNacc_list = []
    every_ned_list = []
    total_num = 0
    total_True_num = 0
    total_ned_list = []
    total_eff_stats = None
    for data_dirs in data_dirs_list:
        for datadir in data_dirs:
            dataset_name = datadir[:-1].split('/')[-1] if datadir.endswith('/') else datadir.split('/')[-1]
            pnacc, ned_mean, num, eff_stats = dump_predictions_with_efficiency(
                trainer,
                datadir,
                output_log,
                dataset_name,
                image_bytes,
                infer_branch=infer_branch,
            )
            print(f"{dataset_name}:\t\t acc: {100 * pnacc:6g}, norm_edit_dis:{100 * ned_mean:6g}")
            print_efficiency_summary(finalize_efficiency_stats(eff_stats))
            every_PNacc_list.append(pnacc)
            every_ned_list.append(ned_mean)
            total_num += num
            total_True_num += int(pnacc * num)
            total_ned_list.extend([ned_mean] * num)
            total_eff_stats = merge_efficiency_stats(total_eff_stats, eff_stats)

    try:
        import pandas as pd
        df = pd.DataFrame(output_log)
        df.to_excel(save_pred_xlsx, index=False)
        try:
            from openpyxl import load_workbook
            from openpyxl.drawing.image import Image as OpenpyxlImage
            from openpyxl.utils import get_column_letter

            wb = load_workbook(save_pred_xlsx)
            ws = wb.active
            img_col = ws.max_column + 1
            ws.cell(row=1, column=img_col, value='image')
            img_col_letter = get_column_letter(img_col)

            target_px = 160
            ws.column_dimensions[img_col_letter].width = max(ws.column_dimensions[img_col_letter].width or 0, target_px / 7.0)

            embedded = 0
            for r_idx, data in enumerate(image_bytes, start=2):
                if not data:
                    continue
                img_obj = OpenpyxlImage(io.BytesIO(data))
                try:
                    with Image.open(io.BytesIO(data)) as pil_img:
                        w, h = pil_img.size
                except Exception:
                    w, h = None, None

                img_obj.width = target_px
                if w and h and w > 0:
                    img_obj.height = h * (target_px / float(w))
                ws.row_dimensions[r_idx].height = max(ws.row_dimensions[r_idx].height or 0, img_obj.height * 0.75)

                img_obj.anchor = f"{img_col_letter}{r_idx}"
                ws.add_image(img_obj)
                embedded += 1

            print(f"[INFO] Embedded {embedded} images into Excel")
            wb.save(save_pred_xlsx)
        except Exception as embed_err:
            print(f"[WARN] Failed to embed images into XLSX ({embed_err}). Ensure openpyxl is installed.")
        # 汇总日志
        total_acc = (total_True_num / total_num) if total_num else 0.0
        total_ned = float(np.mean(total_ned_list)) if total_ned_list else 0.0
        s_mean_acc = float(np.mean(every_PNacc_list)) if every_PNacc_list else 0.0
        s_mean_ned = float(np.mean(every_ned_list)) if every_ned_list else 0.0
        if every_PNacc_list:
            acc_arr = np.array(every_PNacc_list, dtype=np.float32)
            ned_arr = np.array(every_ned_list, dtype=np.float32)
            if len(acc_arr) == len(S_WEIGHT):
                weights = S_WEIGHT / np.sum(S_WEIGHT)
                s_weight_acc = float(np.sum(acc_arr * weights))
                s_weight_ned = float(np.sum(ned_arr * weights))
            else:
                print(f"[WARN] S_WEIGHT length mismatch: metrics={len(acc_arr)}, weights={len(S_WEIGHT)}. Fallback to S_mean.")
                s_weight_acc = s_mean_acc
                s_weight_ned = s_mean_ned
        else:
            s_weight_acc = 0.0
            s_weight_ned = 0.0
        print(f"total:\t\t acc: {100 * total_acc:6g}, norm_edit_dis:{100 * total_ned:6g}")
        print(f"S_mean:\t\t acc: {100 * s_mean_acc:6g}, norm_edit_dis:{100 * s_mean_ned:6g}")
        print(f"S_weight:\t\t acc: {100 * s_weight_acc:6g}, norm_edit_dis:{100 * s_weight_ned:6g}")
        if total_eff_stats is not None:
            print_efficiency_summary(finalize_efficiency_stats(total_eff_stats))
        print(f'Predictions (with NED) saved to {save_pred_xlsx}')
    except Exception as e:
        print(f'[WARN] Failed to save XLSX ({e}). Install pandas & openpyxl to enable XLSX export.')


if __name__ == '__main__':
    main()
