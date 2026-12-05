# Case studies (test split)

## baseline_whole_image

### Success examples
- query `obj_017/view_04_angm70` (angle=-70.0, bright): top1=obj_017 (correct)
- query `obj_011/view_00_angm70` (angle=-70.0, normal): top1=obj_011 (correct)

### Failure examples
- query `obj_017/view_00_angm50` (angle=-50.0, normal): top5=['obj_001', 'obj_017', 'obj_017', 'obj_021', 'obj_009'] (gt=obj_017)
- query `obj_012/view_07_angp10` (angle=10.0, bright): top5=['obj_004', 'obj_016', 'obj_000', 'obj_012', 'obj_000'] (gt=obj_012)
- query `obj_007/view_02_angp50` (angle=50.0, dim): top5=['obj_019', 'obj_003', 'obj_007', 'obj_016', 'obj_011'] (gt=obj_007)

## baseline_center_crop

### Success examples
- query `obj_017/view_04_angm70` (angle=-70.0, bright): top1=obj_017 (correct)
- query `obj_017/view_00_angm50` (angle=-50.0, normal): top1=obj_017 (correct)

### Failure examples
- query `obj_009/view_04_angp70` (angle=70.0, bright): top5=['obj_001', 'obj_009', 'obj_009', 'obj_017', 'obj_017'] (gt=obj_009)
- query `obj_000/view_06_angm70` (angle=-70.0, normal): top5=['obj_016', 'obj_000', 'obj_016', 'obj_000', 'obj_019'] (gt=obj_000)
- query `obj_000/view_03_angp70` (angle=70.0, normal): top5=['obj_016', 'obj_016', 'obj_000', 'obj_000', 'obj_008'] (gt=obj_000)

## proposed_fg_multiview_mean

### Success examples
- query `obj_017/view_04_angm70` (angle=-70.0, bright): top1=obj_017 (correct)
- query `obj_017/view_00_angm50` (angle=-50.0, normal): top1=obj_017 (correct)

### Failure examples
- query `obj_001/view_01_angp70` (angle=70.0, bright): top5=['obj_017', 'obj_001', 'obj_009', 'obj_021', 'obj_004'] (gt=obj_001)
- query `obj_009/view_04_angp70` (angle=70.0, bright): top5=['obj_017', 'obj_009', 'obj_001', 'obj_021', 'obj_004'] (gt=obj_009)
- query `obj_000/view_06_angm70` (angle=-70.0, normal): top5=['obj_008', 'obj_000', 'obj_016', 'obj_020', 'obj_003'] (gt=obj_000)
