# Short_CoT_Generate

## 用途

生成、筛分和回修短思维链数据（short CoT）。

## 三步流程

```bash
cd Short_CoT_Generate
python 1.run.py --input ../train_prompt_formatted.json --output train_short_cot.json
python 2.split_short_cot_gt_rejected.py --input train_short_cot.json --output train_short_cot_gt_rejected.json
python 3.correct_rejected_short_cot_gt.py --input train_short_cot.json --rejected train_short_cot_gt_rejected.json --output train_short_cot_gt.json
```

## 输出

- `train_short_cot.json`
- `train_short_cot_gt_rejected.json`
- `train_short_cot_gt.json`
- `train_short_cot_gt_rejected_still.json`

