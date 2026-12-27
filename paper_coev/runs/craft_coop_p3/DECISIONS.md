# P3 决策索引

点击阶段名查看原始输入，点击技能数量查看原始输出。每队前四行是提前提交的课程，第一轮为预定和连续反馈共用。full 使用最近测量，late 只在第四轮接收新反馈。表中开发成绩在训练结束后填入。预定课程制定时只看到了基座数据。

技能符号与动作编号见[实验方法](METHOD.md)。可区分动作的特征只说明有机会影响决策。是否改变结果见[逐技能关闭实验](skills.csv)。

## 团队 23101

| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |
|---|---:|---:|---:|---|
| [open1](23101/calls/open1/try_00/prompt.txt) | [4 / 0](23101/calls/open1/try_00/response.json) | 4 / 12 | 656 | supplier_approach, deliver_on_request, request_and_finish, table_and_local_wood |
| [open2](23101/calls/open2/try_00/prompt.txt) | [2 / 0](23101/calls/open2/try_00/response.json) | 6 / 21 | 799 | supplier_detour, table_dispatch |
| [open3](23101/calls/open3/try_00/prompt.txt) | [1 / 1](23101/calls/open3/try_00/response.json) | 7 / 25 | 880 | anticipate_harvest |
| [open4](23101/calls/open4/try_00/prompt.txt) | [2 / 0](23101/calls/open4/try_00/response.json) | 9 / 34 | 949 | wood_on_the_way, receive_at_table |
| [full2](23101/calls/full2/try_00/prompt.txt) | [4 / 0](23101/calls/full2/try_00/response.json) | 8 / 23 | 957 | table_detour, supplier_detour, supplier_final_approach, request_before_harvest |
| [full3](23101/calls/full3/try_00/prompt.txt) | [2 / 2](23101/calls/full3/try_00/response.json) | 10 / 29 | 1023 | supplier_clear_path, bypass_spare_tree |
| [full4](23101/calls/full4/try_00/prompt.txt) | [1 / 0](23101/calls/full4/try_00/response.json) | 11 / 31 | 1023 | supplier_stop_and_harvest |
| [late4](23101/calls/late4/try_00/prompt.txt) | [1 / 0](23101/calls/late4/try_00/response.json) | 8 / 29 | 1024 | warrior_detour |

## 团队 23102

| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |
|---|---:|---:|---:|---|
| [open1](23102/calls/open1/try_00/prompt.txt) | [5 / 0](23102/calls/open1/try_00/response.json) | 5 / 12 | 660 | approach_and_face, harvest_then_release, request_handoff, table_and_local_wood, craft_now |
| [open2](23102/calls/open2/try_00/prompt.txt) | [3 / 0](23102/calls/open2/try_00/response.json) | 8 / 17 | 770 | request_on_harvest, align_for_harvest, last_material_request |
| [open3](23102/calls/open3/try_00/prompt.txt) | [2 / 0](23102/calls/open3/try_00/response.json) | 10 / 24 | 911 | perpendicular_detour, table_sequence |
| [open4](23102/calls/open4/try_00/prompt.txt) | [1 / 0](23102/calls/open4/try_00/response.json) | 11 / 29 | 993 | local_wood_bypass |
| [full2](23102/calls/full2/try_00/prompt.txt) | [3 / 0](23102/calls/full2/try_00/response.json) | 8 / 20 | 812 | bypass_horizontal_obstacle, bypass_vertical_obstacle, continue_past_obstacle |
| [full3](23102/calls/full3/try_00/prompt.txt) | [3 / 0](23102/calls/full3/try_00/response.json) | 11 / 30 | 1010 | forager_open_route, miner_open_route, table_route_during_requests |
| [full4](23102/calls/full4/try_00/prompt.txt) | [2 / 1](23102/calls/full4/try_00/response.json) | 13 / 35 | 1015 | cover_pending_harvest, clear_table_detour |
| [late4](23102/calls/late4/try_00/prompt.txt) | [2 / 0](23102/calls/late4/try_00/response.json) | 12 / 28 | 1006 | straight_or_bypass, continue_around_wall |

## 团队 23103

| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |
|---|---:|---:|---:|---|
| [open1](23103/calls/open1/try_00/prompt.txt) | [7 / 0](23103/calls/open1/try_00/response.json) | 7 / 34 | 686 | secure_stone, secure_wood, table_and_local_wood, forager_approach, miner_approach, immediate_delivery, finish_sword |
| [open2](23103/calls/open2/try_00/prompt.txt) | [2 / 0](23103/calls/open2/try_00/response.json) | 9 / 48 | 737 | request_on_harvest, supplier_final_turn |
| [open3](23103/calls/open3/try_00/prompt.txt) | [2 / 0](23103/calls/open3/try_00/response.json) | 11 / 61 | 783 | clear_waiting_stock, short_local_harvest |
| [open4](23103/calls/open4/try_00/prompt.txt) | [2 / 0](23103/calls/open4/try_00/response.json) | 13 / 69 | 842 | preserve_finish_budget, straight_harvest_finish |
| [full2](23103/calls/full2/try_00/prompt.txt) | [4 / 0](23103/calls/full2/try_00/response.json) | 11 / 46 | 885 | warrior_wall_bypass, forager_wall_bypass, miner_wall_bypass, continue_detour |
| [full3](23103/calls/full3/try_00/prompt.txt) | [2 / 4](23103/calls/full3/try_00/response.json) | 13 / 52 | 1010 | miner_open_route, forager_open_route |
| [full4](23103/calls/full4/try_00/prompt.txt) | [2 / 1](23103/calls/full4/try_00/response.json) | 15 / 60 | 1019 | warrior_clear_route, local_wood_deadline |
| [late4](23103/calls/late4/try_00/prompt.txt) | [3 / 1](23103/calls/late4/try_00/response.json) | 14 / 80 | 1003 | forager_detour, miner_detour, table_bypass |

## 团队 23104

| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |
|---|---:|---:|---:|---|
| [open1](23104/calls/open1/try_00/prompt.txt) | [3 / 0](23104/calls/open1/try_00/response.json) | 3 / 14 | 584 | supplier_alignment, request_handoff, table_finish |
| [open2](23104/calls/open2/try_00/prompt.txt) | [2 / 0](23104/calls/open2/try_00/response.json) | 5 / 21 | 704 | anticipate_supply, straight_approach |
| [open3](23104/calls/open3/try_00/prompt.txt) | [3 / 0](23104/calls/open3/try_00/response.json) | 8 / 27 | 744 | approach_and_craft, next_required_action, supplier_action_sequence |
| [open4](23104/calls/open4/try_00/prompt.txt) | [3 / 1](23104/calls/open4/try_00/response.json) | 11 / 36 | 996 | productive_delivery, supplier_wall_detour, continue_supplier_route |
| [full2](23104/calls/full2/try_00/prompt.txt) | [4 / 0](23104/calls/full2/try_00/response.json) | 7 / 25 | 833 | table_detour, forager_detour, miner_detour, protect_pending_delivery |
| [full3](23104/calls/full3/try_00/prompt.txt) | [3 / 0](23104/calls/full3/try_00/response.json) | 10 / 34 | 1002 | forager_wall_escape, miner_wall_escape, warrior_wall_escape |
| [full4](23104/calls/full4/try_00/prompt.txt) | [3 / 0](23104/calls/full4/try_00/response.json) | 13 / 41 | 1016 | forager_straight_finish, miner_straight_finish, harvest_then_handoff |
| [late4](23104/calls/late4/try_00/prompt.txt) | [3 / 1](23104/calls/late4/try_00/response.json) | 11 / 33 | 1018 | forager_detour, miner_detour, table_bypass |

## 团队 23105

| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |
|---|---:|---:|---:|---|
| [open1](23105/calls/open1/try_00/prompt.txt) | [5 / 0](23105/calls/open1/try_00/response.json) | 5 / 19 | 648 | supply_approach, dispatch, request_pipeline, table_and_local_wood, finish_sword |
| [open2](23105/calls/open2/try_00/prompt.txt) | [2 / 0](23105/calls/open2/try_00/response.json) | 7 / 29 | 804 | use_stock_at_table, navigate_around_walls |
| [open3](23105/calls/open3/try_00/prompt.txt) | [2 / 0](23105/calls/open3/try_00/response.json) | 9 / 38 | 1001 | local_wood_stone_order, complete_next_interaction |
| [open4](23105/calls/open4/try_00/prompt.txt) | [1 / 1](23105/calls/open4/try_00/response.json) | 10 / 44 | 1017 | request_on_harvest |
| [full2](23105/calls/full2/try_00/prompt.txt) | [3 / 0](23105/calls/full2/try_00/response.json) | 8 / 32 | 824 | supplier_detour, table_detour, finish_harvest |
| [full3](23105/calls/full3/try_00/prompt.txt) | [4 / 0](23105/calls/full3/try_00/response.json) | 12 / 46 | 1012 | horizontal_bypass, vertical_bypass, continue_around_wall, delivery_deadline |
| [full4](23105/calls/full4/try_00/prompt.txt) | [2 / 2](23105/calls/full4/try_00/response.json) | 14 / 52 | 1023 | straight_harvest_approach, reserve_first_harvest |
| [late4](23105/calls/late4/try_00/prompt.txt) | [2 / 0](23105/calls/late4/try_00/response.json) | 11 / 44 | 1020 | harvest_handoff_timing, sidestep_blocked_axis |

## 团队 23106

| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |
|---|---:|---:|---:|---|
| [open1](23106/calls/open1/try_00/prompt.txt) | [6 / 0](23106/calls/open1/try_00/response.json) | 6 / 15 | 686 | forager_route, miner_route, opening_request, delivery_handoff, table_while_waiting, finish_sword |
| [open2](23106/calls/open2/try_00/prompt.txt) | [3 / 1](23106/calls/open2/try_00/response.json) | 9 / 20 | 1000 | blocked_axis_detour, continue_around_wall, request_on_harvest |
| [open3](23106/calls/open3/try_00/prompt.txt) | [2 / 2](23106/calls/open3/try_00/response.json) | 11 / 26 | 1003 | local_wood_during_stone_delivery, protect_crafting_range |
| [open4](23106/calls/open4/try_00/prompt.txt) | [2 / 0](23106/calls/open4/try_00/response.json) | 13 / 28 | 1005 | align_before_harvest, choose_open_approach |
| [full2](23106/calls/full2/try_00/prompt.txt) | [2 / 1](23106/calls/full2/try_00/response.json) | 8 / 19 | 979 | wall_detour, supplier_final_approach |
| [full3](23106/calls/full3/try_00/prompt.txt) | [2 / 0](23106/calls/full3/try_00/response.json) | 10 / 24 | 1011 | harvest_request_timing, adjacent_wood_backup |
| [full4](23106/calls/full4/try_00/prompt.txt) | [2 / 0](23106/calls/full4/try_00/response.json) | 12 / 28 | 946 | table_obstacle_bypass, straight_harvest_entry |
| [late4](23106/calls/late4/try_00/prompt.txt) | [1 / 1](23106/calls/late4/try_00/response.json) | 12 / 28 | 1012 | clear_table_approach |

## 团队 23107

| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |
|---|---:|---:|---:|---|
| [open1](23107/calls/open1/try_00/prompt.txt) | [4 / 0](23107/calls/open1/try_00/response.json) | 4 / 21 | 675 | ChainRequests, ForagerService, MinerService, TableFinish |
| [open2](23107/calls/open2/try_00/prompt.txt) | [3 / 0](23107/calls/open2/try_00/response.json) | 7 / 30 | 950 | TableBypass, StraightApproach, LocalWoodBackup |
| [open3](23107/calls/open3/try_00/prompt.txt) | [2 / 0](23107/calls/open3/try_00/response.json) | 9 / 37 | 1017 | OrderByArrival, FinishSequence |
| [open4](23107/calls/open4/try_00/prompt.txt) | [2 / 3](23107/calls/open4/try_00/response.json) | 11 / 45 | 1015 | TravelDuringService, ParallelHandoff |
| [full2](23107/calls/full2/try_00/prompt.txt) | [2 / 2](23107/calls/full2/try_00/response.json) | 6 / 29 | 991 | TableDetour, ContinueDetour |
| [full3](23107/calls/full3/try_00/prompt.txt) | [2 / 0](23107/calls/full3/try_00/response.json) | 8 / 37 | 1014 | HarvestTiming, WallExit |
| [full4](23107/calls/full4/try_00/prompt.txt) | [3 / 0](23107/calls/full4/try_00/response.json) | 11 / 43 | 1021 | TreeBypass, DeliverySequence, ForagerDeadline |
| [late4](23107/calls/late4/try_00/prompt.txt) | [1 / 1](23107/calls/late4/try_00/response.json) | 10 / 38 | 1021 | ClearTableRoute |

## 团队 23108

| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |
|---|---:|---:|---:|---|
| [open1](23108/calls/open1/try_00/prompt.txt) | [4 / 0](23108/calls/open1/try_00/response.json) | 4 / 23 | 641 | forager_fulfil, miner_fulfil, order_handoff_finish, travel_during_supply |
| [open2](23108/calls/open2/try_00/prompt.txt) | [2 / 0](23108/calls/open2/try_00/response.json) | 6 / 30 | 785 | warrior_useful_turn, straight_harvest_approach |
| [open3](23108/calls/open3/try_00/prompt.txt) | [2 / 0](23108/calls/open3/try_00/response.json) | 8 / 38 | 842 | request_on_harvest, wood_on_table_route |
| [open4](23108/calls/open4/try_00/prompt.txt) | [3 / 0](23108/calls/open4/try_00/response.json) | 11 / 49 | 845 | opening_request, adjacent_local_supply, blocked_warrior_recovery |
| [full2](23108/calls/full2/try_00/prompt.txt) | [4 / 1](23108/calls/full2/try_00/response.json) | 8 / 43 | 884 | forager_detour, miner_detour, table_route, reserve_during_harvest |
| [full3](23108/calls/full3/try_00/prompt.txt) | [3 / 3](23108/calls/full3/try_00/response.json) | 11 / 50 | 1007 | forager_bypass, miner_bypass, table_bypass |
| [full4](23108/calls/full4/try_00/prompt.txt) | [1 / 4](23108/calls/full4/try_00/response.json) | 12 / 55 | 1024 | blocked_table_step |
| [late4](23108/calls/late4/try_00/prompt.txt) | [1 / 3](23108/calls/late4/try_00/response.json) | 9 / 42 | 1015 | supplier_wall_bypass |

## 团队 23109

| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |
|---|---:|---:|---:|---|
| [open1](23109/calls/open1/try_00/prompt.txt) | [4 / 0](23109/calls/open1/try_00/response.json) | 4 / 21 | 690 | request_pipeline, supplier_approach, table_route, complete_interaction |
| [open2](23109/calls/open2/try_00/prompt.txt) | [3 / 0](23109/calls/open2/try_00/response.json) | 7 / 30 | 839 | reserve_harvest, align_before_harvest, table_wall_detour |
| [open3](23109/calls/open3/try_00/prompt.txt) | [2 / 0](23109/calls/open3/try_00/response.json) | 9 / 35 | 847 | local_wood_while_waiting, last_two_requests |
| [open4](23109/calls/open4/try_00/prompt.txt) | [1 / 1](23109/calls/open4/try_00/response.json) | 10 / 40 | 945 | supplier_wall_recovery |
| [full2](23109/calls/full2/try_00/prompt.txt) | [3 / 0](23109/calls/full2/try_00/response.json) | 7 / 32 | 857 | supplier_sidestep, advance_past_wall, table_sidestep |
| [full3](23109/calls/full3/try_00/prompt.txt) | [2 / 2](23109/calls/full3/try_00/response.json) | 9 / 38 | 1011 | open_supplier_route, request_during_harvest |
| [full4](23109/calls/full4/try_00/prompt.txt) | [1 / 2](23109/calls/full4/try_00/response.json) | 10 / 40 | 1021 | clear_table_path |
| [late4](23109/calls/late4/try_00/prompt.txt) | [2 / 2](23109/calls/late4/try_00/response.json) | 11 / 41 | 1007 | supplier_wall_bypass, pass_the_wall |

## 团队 23110

| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |
|---|---:|---:|---:|---|
| [open1](23110/calls/open1/try_00/prompt.txt) | [4 / 0](23110/calls/open1/try_00/response.json) | 4 / 20 | 763 | supplier_approach, complete_interaction, request_pipeline, table_position |
| [open2](23110/calls/open2/try_00/prompt.txt) | [3 / 0](23110/calls/open2/try_00/response.json) | 7 / 31 | 942 | last_request, supplier_wall_bypass, local_wood_parallel |
| [open3](23110/calls/open3/try_00/prompt.txt) | [2 / 1](23110/calls/open3/try_00/response.json) | 9 / 40 | 1021 | reserve_first_supply, approach_local_wood |
| [open4](23110/calls/open4/try_00/prompt.txt) | [3 / 0](23110/calls/open4/try_00/response.json) | 12 / 50 | 1022 | supplier_straight_finish, warrior_table_bypass, redirect_stalled_request |
| [full2](23110/calls/full2/try_00/prompt.txt) | [3 / 0](23110/calls/full2/try_00/response.json) | 7 / 26 | 937 | table_detour, supplier_detour, travel_between_requests |
| [full3](23110/calls/full3/try_00/prompt.txt) | [1 / 0](23110/calls/full3/try_00/response.json) | 8 / 28 | 1016 | supplier_clear_route |
| [full4](23110/calls/full4/try_00/prompt.txt) | [1 / 1](23110/calls/full4/try_00/response.json) | 9 / 29 | 1022 | hold_through_harvest |
| [late4](23110/calls/late4/try_00/prompt.txt) | [1 / 1](23110/calls/late4/try_00/response.json) | 10 / 43 | 1020 | table_obstacle_recovery |

## 团队 23111

| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |
|---|---:|---:|---:|---|
| [open1](23111/calls/open1/try_00/prompt.txt) | [4 / 0](23111/calls/open1/try_00/response.json) | 4 / 12 | 628 | supplier_approach, finish_in_reach, overlap_requests, table_during_wait |
| [open2](23111/calls/open2/try_00/prompt.txt) | [2 / 1](23111/calls/open2/try_00/response.json) | 6 / 19 | 740 | open_supplier_axis, wood_along_table_route |
| [open3](23111/calls/open3/try_00/prompt.txt) | [2 / 0](23111/calls/open3/try_00/response.json) | 8 / 23 | 814 | straight_harvest_entry, request_on_harvest |
| [open4](23111/calls/open4/try_00/prompt.txt) | [2 / 0](23111/calls/open4/try_00/response.json) | 10 / 29 | 980 | clear_table_step, reserve_request_window |
| [full2](23111/calls/full2/try_00/prompt.txt) | [2 / 0](23111/calls/full2/try_00/response.json) | 6 / 19 | 870 | bypass_obstruction, sustain_navigation |
| [full3](23111/calls/full3/try_00/prompt.txt) | [1 / 1](23111/calls/full3/try_00/response.json) | 7 / 25 | 1010 | open_axis_route |
| [full4](23111/calls/full4/try_00/prompt.txt) | [2 / 2](23111/calls/full4/try_00/response.json) | 9 / 29 | 1020 | tree_aware_route, harvest_then_switch |
| [late4](23111/calls/late4/try_00/prompt.txt) | [3 / 0](23111/calls/late4/try_00/response.json) | 11 / 30 | 1017 | table_wall_bypass, supplier_wall_bypass, continue_around_wall |

## 团队 23112

| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |
|---|---:|---:|---:|---|
| [open1](23112/calls/open1/try_00/prompt.txt) | [5 / 0](23112/calls/open1/try_00/response.json) | 5 / 26 | 785 | forager_route, miner_route, table_approach, overlap_requests, finish_at_table |
| [open2](23112/calls/open2/try_00/prompt.txt) | [3 / 2](23112/calls/open2/try_00/response.json) | 8 / 38 | 1017 | vertical_route, horizontal_route, delivery_window |
| [open3](23112/calls/open3/try_00/prompt.txt) | [1 / 2](23112/calls/open3/try_00/response.json) | 9 / 42 | 1018 | local_wood_fallback |
| [open4](23112/calls/open4/try_00/prompt.txt) | [2 / 0](23112/calls/open4/try_00/response.json) | 11 / 45 | 1019 | straight_arrival, request_through_craft |
| [full2](23112/calls/full2/try_00/prompt.txt) | [3 / 0](23112/calls/full2/try_00/response.json) | 8 / 35 | 1007 | warrior_wall_detour, miner_wall_detour, forager_wall_detour |
| [full3](23112/calls/full3/try_00/prompt.txt) | [2 / 0](23112/calls/full3/try_00/response.json) | 10 / 41 | 1023 | hold_through_harvest, bypass_blocked_approach |
| [full4](23112/calls/full4/try_00/prompt.txt) | [1 / 1](23112/calls/full4/try_00/response.json) | 11 / 44 | 1024 | forager_straight_finish |
| [late4](23112/calls/late4/try_00/prompt.txt) | [1 / 3](23112/calls/late4/try_00/response.json) | 10 / 43 | 1024 | straight_harvest_approach |

## 团队 23113

| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |
|---|---:|---:|---:|---|
| [open1](23113/calls/open1/try_00/prompt.txt) | [5 / 0](23113/calls/open1/try_00/response.json) | 5 / 15 | 705 | Supplier approach, Harvest and dispatch, Overlapping requests, Table positioning, Take the available interaction |
| [open2](23113/calls/open2/try_00/prompt.txt) | [2 / 1](23113/calls/open2/try_00/response.json) | 7 / 20 | 775 | Request during harvest, Supplier wall detour |
| [open3](23113/calls/open3/try_00/prompt.txt) | [2 / 0](23113/calls/open3/try_00/response.json) | 9 / 31 | 938 | Warrior time budget, Wood on the way |
| [open4](23113/calls/open4/try_00/prompt.txt) | [2 / 0](23113/calls/open4/try_00/response.json) | 11 / 38 | 1011 | Turn toward adjacent resource, Make the delivery tick count |
| [full2](23113/calls/full2/try_00/prompt.txt) | [4 / 0](23113/calls/full2/try_00/response.json) | 9 / 28 | 837 | Supplier sidestep, Continue around the wall, Table bypass, Hold through harvest |
| [full3](23113/calls/full3/try_00/prompt.txt) | [2 / 0](23113/calls/full3/try_00/response.json) | 11 / 32 | 1003 | Forager open route, Miner open route |
| [full4](23113/calls/full4/try_00/prompt.txt) | [1 / 2](23113/calls/full4/try_00/response.json) | 12 / 35 | 1018 | Walk around the standing tree |
| [late4](23113/calls/late4/try_00/prompt.txt) | [3 / 0](23113/calls/late4/try_00/response.json) | 12 / 38 | 1015 | Warrior wall bypass, Continue around the wall, Straight harvest finish |

## 团队 23114

| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |
|---|---:|---:|---:|---|
| [open1](23114/calls/open1/try_00/prompt.txt) | [4 / 0](23114/calls/open1/try_00/response.json) | 4 / 20 | 663 | approach_and_face, finish_ready_interaction, schedule_deliveries, table_and_request_retention |
| [open2](23114/calls/open2/try_00/prompt.txt) | [2 / 0](23114/calls/open2/try_00/response.json) | 6 / 28 | 743 | align_final_approach, local_wood_remote_stone |
| [open3](23114/calls/open3/try_00/prompt.txt) | [2 / 1](23114/calls/open3/try_00/response.json) | 8 / 35 | 776 | match_next_delivery, diagonal_local_approach |
| [open4](23114/calls/open4/try_00/prompt.txt) | [2 / 0](23114/calls/open4/try_00/response.json) | 10 / 41 | 906 | finish_straight_run, harvest_then_switch |
| [full2](23114/calls/full2/try_00/prompt.txt) | [2 / 0](23114/calls/full2/try_00/response.json) | 6 / 30 | 917 | warrior_obstacle_recovery, supplier_wall_bypass |
| [full3](23114/calls/full3/try_00/prompt.txt) | [1 / 1](23114/calls/full3/try_00/response.json) | 7 / 33 | 1021 | supplier_straight_finish |
| [full4](23114/calls/full4/try_00/prompt.txt) | [2 / 0](23114/calls/full4/try_00/response.json) | 9 / 38 | 1022 | clear_table_detour, local_wood_insurance |
| [late4](23114/calls/late4/try_00/prompt.txt) | [3 / 3](23114/calls/late4/try_00/response.json) | 11 / 44 | 1013 | supplier_wall_detour, continue_past_wall, warrior_wall_detour |

## 团队 23115

| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |
|---|---:|---:|---:|---|
| [open1](23115/calls/open1/try_00/prompt.txt) | [7 / 0](23115/calls/open1/try_00/response.json) | 7 / 24 | 689 | forager_collect, miner_collect, send_on_request, pipeline_requests, table_position, complete_warrior_step, craft_now |
| [open2](23115/calls/open2/try_00/prompt.txt) | [2 / 1](23115/calls/open2/try_00/response.json) | 9 / 27 | 783 | align_for_harvest, anticipate_harvest |
| [open3](23115/calls/open3/try_00/prompt.txt) | [2 / 0](23115/calls/open3/try_00/response.json) | 11 / 34 | 850 | local_wood_during_mining, supplier_break_repetition |
| [open4](23115/calls/open4/try_00/prompt.txt) | [1 / 0](23115/calls/open4/try_00/response.json) | 12 / 36 | 1012 | supplier_wall_detour |
| [full2](23115/calls/full2/try_00/prompt.txt) | [4 / 0](23115/calls/full2/try_00/response.json) | 11 / 38 | 1004 | warrior_wall_detour, forager_wall_detour, miner_wall_detour, continue_around_wall |
| [full3](23115/calls/full3/try_00/prompt.txt) | [2 / 1](23115/calls/full3/try_00/response.json) | 13 / 44 | 1017 | pass_tree_or_wall, hold_through_harvest |
| [full4](23115/calls/full4/try_00/prompt.txt) | [3 / 2](23115/calls/full4/try_00/response.json) | 16 / 48 | 1023 | align_final_approach, request_during_harvest, stay_in_crafting_range |
| [late4](23115/calls/late4/try_00/prompt.txt) | [3 / 1](23115/calls/late4/try_00/response.json) | 14 / 44 | 1014 | forager_wall_detour, miner_wall_detour, warrior_table_detour |

## 团队 23116

| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |
|---|---:|---:|---:|---|
| [open1](23116/calls/open1/try_00/prompt.txt) | [5 / 0](23116/calls/open1/try_00/response.json) | 5 / 22 | 682 | forager_route, miner_route, request_overlap, table_and_local_wood, execute_ready |
| [open2](23116/calls/open2/try_00/prompt.txt) | [3 / 1](23116/calls/open2/try_00/response.json) | 8 / 27 | 910 | forager_open_axis, miner_open_axis, anticipate_harvest |
| [open3](23116/calls/open3/try_00/prompt.txt) | [2 / 0](23116/calls/open3/try_00/response.json) | 10 / 33 | 995 | schedule_final_approach, local_wood_fallback |
| [open4](23116/calls/open4/try_00/prompt.txt) | [3 / 0](23116/calls/open4/try_00/response.json) | 13 / 38 | 1008 | forager_committed_route, miner_committed_route, secure_second_material |
| [full2](23116/calls/full2/try_00/prompt.txt) | [2 / 0](23116/calls/full2/try_00/response.json) | 7 / 32 | 964 | warrior_detour, final_request |
| [full3](23116/calls/full3/try_00/prompt.txt) | [2 / 0](23116/calls/full3/try_00/response.json) | 9 / 36 | 1007 | open_axis, harvest_deadline |
| [full4](23116/calls/full4/try_00/prompt.txt) | [2 / 0](23116/calls/full4/try_00/response.json) | 11 / 41 | 1013 | harvest_reservation, clear_table_approach |
| [late4](23116/calls/late4/try_00/prompt.txt) | [1 / 2](23116/calls/late4/try_00/response.json) | 11 / 36 | 1007 | deadline_route |
