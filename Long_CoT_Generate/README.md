# Long_CoT_Generate

## 用途

生成、筛分和回修长思维链数据（long CoT）。

## 三步流程

```bash
cd Long_CoT_Generate
python 1.run.py --input ../train_prompt_formatted.json --output train_long_cot.json
python 2.split_long_cot_gt_rejected.py --input train_long_cot.json --output train_long_cot_gt_rejected.json
python 3.correct_rejected_long_cot_gt.py --input train_long_cot.json --rejected train_long_cot_gt_rejected.json --output train_long_cot_gt.json
```

## 输出

- `train_long_cot.json`
- `train_long_cot_gt_rejected.json`
- `train_long_cot_gt.json`
- `train_long_cot_gt_rejected_still.json`

