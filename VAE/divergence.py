"""用三个简单的一维分布，直观理解三种分布差异的计算方法。

目标
----
把相同的三组分布，分别交给 KL、MMD² 和 Wasserstein W₁ 比较，输出三张
3×3 表格。重点是理解每个公式在比较什么，而不是用数值大小评选最佳方法。
本文件是独立教学示例，仅依赖 PyTorch 与标准库，不涉及 CVAE 或训练。

三个分布
--------
A：标准正态，均值 0、标准差 1。
B：正态，均值 10、标准差 20；N(mu, variance) 记法写作 N(10, 400)。
C：[-100, 100] 上的均匀分布，区间内密度恒为 1/200，区间外为 0。

整体思路
--------
1. KL：我们知道三个分布的密度公式，因此直接计算真实分布的解析 KL。
   它比较“P 常出现的位置，在 Q 看来有多不可能”，有方向。正态在均匀区间外
   仍有正概率，所以正态到均匀的 KL 是 inf；少量采样可能漏掉这个事实。
2. MMD²：每个分布抽一组样本，通过 Gaussian 核把点之间的距离变成相似度。
   比较两组内部与两组之间的平均相似度，估计分布的核均值差的平方。
3. W₁：复用这些样本，各自排序后配对，计算平均需要移动多远。对一维、等权、
   等量样本，这样配对就是最省力的运输方案。

理解结果时
----------
KL 表是解析值；另两张表基于有限样本，是原分布对应量的估计。默认每组抽
1000 个、固定 seed=42，既方便复现又比 10 个样本更稳定。所有配对复用同一组
样本，包括对角线的自比较，因此三张表对角线均为 0。
MMD² 的带宽 sigma 是核函数的尺度，和正态分布的标准差是不同参数。
KL、MMD²、W₁ 的尺度/单位不同，不应跨表直接比较绝对大小。

运行：python divergence.py
逐项查看小样本：python divergence.py --samples 10
改变核的比较尺度：python divergence.py --sigma 5
"""

import argparse
import math

import torch


LABELS = ("A", "B", "C")


def normal_kl(mu_p, std_p, mu_q, std_q):
    """KL(P||Q)：两个一维正态分布，参数是标准差而不是方差。"""
    # KL = E_P[log p(X) - log q(X)]。
    # log 正态密度包含 -(X-mu)²/(2*std²)，在 P 下求期望时：
    # E_P[(X-mu_p)²] = std_p²，
    # E_P[(X-mu_q)²] = std_p² + (mu_p-mu_q)²。
    # 代入即可得到下面的闭式解；只改变方向，分母和对数项就会改变。
    return (
        math.log(std_q / std_p)
        + (std_p**2 + (mu_p - mu_q)**2) / (2 * std_q**2)
        - 0.5
    )


def uniform_normal_kl(low, high, mu, std):
    """KL(Uniform(low,high)||Normal(mu,std)) 的解析值。

    均匀分布内 log p = -log(high-low)；正态 log q 是关于 x 的二次式，
    所以只需要均匀分布的均值和方差，就能精确计算期望，无需采样。
    """
    mean = (low + high) / 2
    variance = (high - low)**2 / 12
    # -E_P[log q(X)] 中的平方项等于 Var_P(X)+(E_P[X]-mu)²。
    # E_P[log p(X)] = -log(high-low)；两部分相加就是 KL(P||Q)。
    return (
        math.log(std) + 0.5 * math.log(2 * math.pi) - math.log(high - low)
        + (variance + (mean - mu)**2) / (2 * std**2)
    )


def kl_matrix():
    """行是 P，列是 Q；正态到有限区间均匀的 KL 严格为无穷大。"""
    # inf 由分布的支持集（概率可能落入的范围）决定，无需抽到区间外的样本。
    # 反向 C→A/B 为有限值，因为正态密度在整个均匀区间内始终大于零。
    # 不给零密度加 epsilon：那会改变这里想要比较的真实分布。
    return torch.tensor([
        [0.0, normal_kl(0, 1, 10, 20), math.inf],
        [normal_kl(10, 20, 0, 1), 0.0, math.inf],
        [uniform_normal_kl(-100, 100, 0, 1),
         uniform_normal_kl(-100, 100, 10, 20), 0.0],
    ], dtype=torch.float64)


def sample_distributions(count, seed):
    """每个分布只采样一次；所有配对复用这些 CPU float64 样本。"""
    # 使用独立 RNG，固定 seed 便于复现，也不消耗调用方的全局随机数序列。
    generator = torch.Generator(device="cpu").manual_seed(seed)
    options = dict(dtype=torch.float64, generator=generator)
    # randn 是标准正态；10+20*randn 把均值变为 10、标准差变为 20。
    # rand 是 [0,1) 均匀采样；-100+200*rand 把区间变为 [-100,100)。
    # 连续分布单个端点的概率为零，不影响这里对 [-100,100] 的建模。
    return (
        torch.randn(count, **options),
        10 + 20 * torch.randn(count, **options),
        -100 + 200 * torch.rand(count, **options),
    )


def gaussian_kernel(first, second, sigma):
    """[N] 与 [M] 样本广播为 [N,M]，每项比较两个点的相似度。"""
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma 必须是有限正数")
    # first[:,None] 是 [N,1]，second[None,:] 是 [1,M]；广播后包含所有点对。
    # k=1 表示两点相同；相距远超过 sigma 时，k 接近 0。
    # 这里 sigma 是核带宽：越大，同样距离下的相似度越高。
    scaled_difference = (first[:, None] - second[None, :]) / sigma
    return torch.exp(-0.5 * scaled_difference.square())


def mmd_squared(first, second, sigma):
    """包含核矩阵对角项的有偏 MMD²，计算经验分布的核均值差。"""
    # 总体定义：E[k(X,X')] + E[k(Y,Y')] - 2 E[k(X,Y)]，
    # 其中 X、X' 独立来自 P，Y、Y' 独立来自 Q。
    # 采样计算时用所有点对平均代替期望，包括 i=j 时 k(x_i,x_i)=1 的项。
    # 因为这些自比较项，有偏估计对独立抽出的两组同分布样本通常也大于零。
    within_first = gaussian_kernel(first, first, sigma).mean()
    within_second = gaussian_kernel(second, second, sigma).mean()
    between = gaussian_kernel(first, second, sigma).mean()
    # 理论上非负；只截掉浮点运算可能带来的微小负值。
    return (within_first + within_second - 2 * between).clamp_min(0)


def wasserstein_1(first, second):
    """等量、等权的一维样本：排序后配对，即最省总移动距离的运输方案。"""
    if first.numel() != second.numel():
        raise ValueError("此排序配对实现要求两组样本数量相同")
    # 一维 W₁ 也可写为两个分布的分位数函数之差的绝对值积分。
    # 每个经验样本都占 1/N 的概率质量，所以按排序后的相同名次配对，
    # 积分就退化为下面的平均绝对差；不能用未排序样本的逐项差代替。
    return (first.sort().values - second.sort().values).abs().mean()


def distance_tables(samples, sigma):
    """真实分布的解析 KL，以及样本经验分布的 MMD²、W₁。"""
    mmd = torch.zeros(3, 3, dtype=torch.float64)
    wasserstein = torch.zeros_like(mmd)
    for i in range(3):
        for j in range(i, 3):
            # 两种样本距离都对称，只算上三角并镜像到下三角。
            # i=j 时传入同一组样本；此时比较的是同一个经验分布，距离为零。
            mmd[i, j] = mmd[j, i] = mmd_squared(samples[i], samples[j], sigma)
            wasserstein[i, j] = wasserstein[j, i] = wasserstein_1(samples[i], samples[j])
    return kl_matrix(), mmd, wasserstein


def print_table(title, matrix):
    print(f"\n{title}")
    print(f"{'P / Q':>8}" + "".join(f"{label:>14}" for label in LABELS))
    for label, row in zip(LABELS, matrix):
        print(f"{label:>8}" + "".join(f"{value.item():14.6f}" for value in row))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("samples 必须为正整数")
    return number


def positive_finite_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("sigma 必须是有限正数")
    return number


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=positive_int, default=1000, help="每个分布的采样数（默认 1000）")
    parser.add_argument("--seed", type=int, default=42, help="采样种子（默认 42）")
    parser.add_argument("--sigma", type=positive_finite_float, default=20.0, help="Gaussian 核带宽（默认 20）")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    torch.set_num_threads(4)
    # 不拟合密度、不标准化；三种方法都针对开头给定的原始分布。
    # 样本只用于 MMD² 和 W₁，解析 KL 不随抽样数或种子变化。
    samples = sample_distributions(args.samples, args.seed)

    print("三个一维分布：")
    print("  A: 标准正态 N(0, 1)，均值 0、标准差 1")
    print("  B: 正态 N(10, 400)，均值 10、标准差 20（方差 400）")
    print("  C: 均匀 Uniform(-100, 100)")
    print(f"采样配置：每个分布 {args.samples} 个，seed={args.seed}，CPU float64；不标准化数据。")
    print("所有配对复用同一组样本，以下展示各组前 10 个（不足则全部展示）：")
    for label, values in zip(LABELS, samples):
        print(f"  {label}: " + ", ".join(f"{value:.4f}" for value in values[:10].tolist()))

    kl, mmd, wasserstein = distance_tables(samples, args.sigma)
    print_table("KL(P || Q) [解析值，单位 nats；行 P → 列 Q]", kl)
    print("  KL(P||Q) = E_P[log p(x) - log q(x)]，衡量在 P 常出现的位置，Q 的密度是否足够。")
    print("  KL 有方向，A→B 与 B→A 不相等；它不是对称距离。")
    print("  A/B→C 为 inf：正态在 [-100,100] 外仍有正概率，但 C 的密度为零。")
    print("  即使有限样本全落在区间内，真实 KL 仍为 inf；不添加 epsilon 或截断尾部。")

    print_table(f"MMD²(P, Q) [Gaussian 核，sigma={args.sigma:g}，有偏样本估计]", mmd)
    print("  k(x,y) = exp(-(x-y)² / (2*sigma²))")
    print("  MMD² = mean k(x_i,x_j) + mean k(y_i,y_j) - 2*mean k(x_i,y_j)")
    print("  前两项看各自内部相似度，第三项看两组之间相似度；两组核均值越接近，MMD² 越小。")
    print("  这里输出平方值 MMD²；带宽 sigma 决定比较尺度，改变它会改变表格数值。")
    print("  同一分布对角线复用完全相同的样本集，所以为零；独立采两组的有偏估计通常大于零。")

    print_table("Wasserstein W₁(P, Q) [等量样本的经验分布距离]", wasserstein)
    print("  W₁ = mean |sort(x)_i - sort(y)_i|，把一组概率质量搬到另一组的最小平均移动距离。")
    print("  此式精确计算经验分布的 W₁；对原始连续分布，它是采样近似，单位与 x 相同。")
    print("\n解读：三种方法的数值尺度不同，不能跨表用绝对值大小判断优劣。")
    print("  MMD² 与 W₁ 对称；三张表对角线均为零。KL 不受 --samples、--seed、--sigma 影响。")
    print("  MMD²、W₁ 的非对角项随采样变化；10 个样本适合查看步骤，1000 个通常更稳定。")


if __name__ == "__main__":
    main()
