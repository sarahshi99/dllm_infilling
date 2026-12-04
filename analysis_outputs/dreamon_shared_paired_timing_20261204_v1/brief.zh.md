# DreamOn 共享 H200 配对计时

固定起点为 `7c0043990ba4e661ad88212a341b5323373013d5`。HumanEval 主评测固定 164 题，MBPP 补充固定 390 题。用同题轮换的三次整段生成观察实际时延，对照放行率匹配的无头 K4 和无头 K2。若整批三轮方向变化、按题重采样区间含 1，或三轮配对总差的标准差不小于总差的绝对值，报告“本轮无法分出快慢”。用诊断中的 CUDA 事件分别观察评分头修正和阈值分数计算。

本机只映射了 H200 GPU 0。同一模型进程完成两套数据的冒烟和诊断，然后先完成 HumanEval 正式计时，再完成 MBPP。冒烟及每次生成均与冻结历史路径核对。发现差异会保存现场并停止，完整三方法小组通过同一个事务写入，恢复时从第一个未提交小组继续。运行日志和 SQLite 位于本输出目录的 `local/`，正式结果、清单、环境和诊断以便携文件交付。

在分支工作树根目录执行：

```bash
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -u -m experiments.fixed_candidate.paired_timing
```
