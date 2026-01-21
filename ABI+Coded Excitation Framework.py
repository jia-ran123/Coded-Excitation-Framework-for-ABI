import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert, convolve
from scipy.interpolate import interp1d

# ====================== genBarkerCode ======================
def genBarkerCode(N):
    """
    生成二进制 Barker 码序列。
    
    参数:
        N: Barker 码长度，有效值为 3, 5, 7, 11, 13。
    
    返回:
        code: 由 1 或 -1 组成的 Barker 码序列。
    """
    if N == 3:
        code = np.array([1, 1, -1])
    elif N == 5:
        code = np.array([1, 1, 1, -1, 1])
    elif N == 7:
        code = np.array([1, 1, 1, -1, -1, 1, -1])
    elif N == 11:
        code = np.array([1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1])
    elif N == 13:
        code = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1])
    else:
        print('Unsupported length!')
        code = np.nan
    return code

# ====================== genCompoundBarkerCode ======================
def genCompoundBarkerCode(N):
    """
    生成复合 Barker 码序列。
    
    参数:
        N: 复合 Barker 码长度，必须能被 Barker 码长度（3,5,7,11,13）整除。
    
    返回:
        code: 由 1 或 -1 组成的复合 Barker 码序列。
    """
    barkerCodeLengths = [3, 5, 7, 11, 13]
    
    # 质因数分解
    def factorize(n):
        factors = []
        i = 2
        while i * i <= n:
            while n % i == 0:
                factors.append(i)
                n //= i
            i += 1
        if n > 1:
            factors.append(n)
        return factors
    
    fac = factorize(N)
    if all(f in barkerCodeLengths for f in fac):
        code = np.array([1])
        for k in range(len(fac)):
            code = np.kron(code, genBarkerCode(fac[k]))
    else:
        print('Invalid length!')
        code = np.nan
    return code

# ====================== genPulseCode ======================
def genPulseCode(fClock, f0, binaryCode, numCycles):
    """
    生成用于 Verasonics 的三态编码激励波形的脉冲码描述。
    
    参数:
        fClock: 时钟频率 (Hz)
        f0: 发射中心频率 (Hz)
        binaryCode: 由 +1 和 -1 组成的二进制码序列
        numCycles: 每个 chip 的周期数
    
    返回:
        pulseCode: 描述三态编码激励波形的矩阵
        encodingChip: 编码 AE_chip 波形
        Tp: encodingChip 的长度
    """
    halfPeriod = int(round((fClock / f0) / 2))
    encodingChip = np.tile(np.concatenate([np.ones(halfPeriod), -1 * np.ones(halfPeriod)]), numCycles)
    Tp = len(encodingChip)
    
    baseCode = np.array([0, halfPeriod, 0, -halfPeriod, numCycles])  # [Z1, P1, Z2, P2, R]
    pulseCode = np.tile(baseCode, (len(binaryCode), 1))
    pulseCode[:, 1] = pulseCode[:, 1] * binaryCode.flatten()
    pulseCode[:, 3] = pulseCode[:, 3] * binaryCode.flatten()
    
    return pulseCode, encodingChip, Tp

# ====================== genDecodingFilter ======================
def genDecodingFilter(code, decodingChip, M, L, Tpfs):
    """
    生成用于编码激励波形的逆滤波器。
    
    参数:
        code: 二进制码序列
        decodingChip: 基脉冲波形（如单周期正弦波）
        M: 用于傅里叶变换的点数，必须大于 L
        L: FIR 滤波器的抽头数
        Tpfs: 上采样因子（通常等于 encodingChip 的长度）
    
    返回:
        g: L 抽头 FIR 解码滤波器（实数列向量）
        C: 二进制码的傅里叶变换
    """
    N = len(code)
    n = np.arange(N)
    f = np.linspace(-1/2, 1/2, M+1)[:-1]
    W1 = np.exp(-1j * 2 * np.pi * f[:, None] * n)
    C = W1 @ code  # 公式 (4)
    
    m = np.arange(M)
    l = np.arange(L)
    W2 = np.exp(-1j * 2 * np.pi * m[:, None] * l / M)
    D = np.exp(-1j * np.pi * f * (L-1)) / (C.conj() * np.exp(1j * np.pi * f * N))  # 公式 (5)
    h = W2.conj().T @ D.conj()  # 公式 (6)
    
    # 上采样并卷积
    h_real = np.real(h)
    h_upsampled = np.zeros((h_real.shape[0] * Tpfs,))
    h_upsampled[::Tpfs] = h_real.flatten()
    
    g = convolve(h_upsampled, np.flip(decodingChip), mode='same')  # 公式 (7)
    g = g * N / M
    
    return g, C

# ====================== pulseCompress ======================
def pulseCompress(data, decodingFilter, fs, fsUpsamp):
    """
    对输入数据执行编码激励脉冲压缩/解码。
    
    参数:
        data: 待解码的声电通道数据（第一个维度为深度维度）
        decodingFilter: 解码滤波器（列向量）
        fs: 数据的轴向采样频率 (Hz)
        fsUpsamp: 解码时使用的采样频率 (Hz)，应为 fs 的整数倍
    
    返回:
        decodedData: 解码后的数据
    """
    L = len(data)
    if fs != fsUpsamp:
        t_orig = np.arange(L) / fs
        t_new = np.arange(0, L/fs, 1/fsUpsamp)
        interp_func = interp1d(t_orig, data, kind='cubic', fill_value=0, bounds_error=False)
        data = interp_func(t_new)
    
    # 卷积（使用 same 模式）
    decodedData = np.convolve(np.flip(data), decodingFilter, mode='same')
    decodedData = np.flip(decodedData)
    
    if fs != fsUpsamp:
        t_new = np.arange(len(decodedData)) / fsUpsamp
        t_orig = np.arange(L) / fs
        interp_func = interp1d(t_new, decodedData, kind='cubic', fill_value=0, bounds_error=False)
        decodedData = interp_func(t_orig)
    
    return decodedData

# ====================== 示例：复合 Barker 编码激励与逆滤波 ======================
if __name__ == "__main__":
    # 生成编码 chip（这里也用作解码 chip）
    f0 = 2.7e6
    fs = 50 * f0
    Ncycles = 1
    tchip = np.arange(0, Ncycles/f0, 1/fs)
    chip = np.sin(2 * np.pi * f0 * tchip)
    Tpfs = len(chip)
    
    # 生成编码激励波形
    N = 25
    code = genCompoundBarkerCode(N)
    codeUpsamp = np.zeros(len(code) * Tpfs)
    codeUpsamp[::Tpfs] = code
    codeUpsamp = codeUpsamp[:-Tpfs+1]  # 去除多余的零
    codedPulse = convolve(chip, codeUpsamp, mode='full')
    
    # 生成解码滤波器
    M = 300  # 傅里叶谱点数
    L = 256  # 滤波器抽头数
    g, C = genDecodingFilter(code, chip, M, L, Tpfs)
    
    # 生成编码激励数据
    target = np.zeros(4000)
    target[len(target)//2] = 1  # 点目标
    data = convolve(target, codedPulse, mode='same')
    
    # 执行脉冲压缩
    compressedPulse = pulseCompress(data, g, fs, fs)
    analytic_signal = hilbert(compressedPulse)
    logCompressedPulse = 20 * np.log10(np.abs(analytic_signal))
    logCompressedPulse = logCompressedPulse - np.max(logCompressedPulse)
    
    # 绘图
    plt.figure(1)
    plt.stem(code, linefmt='k', markerfmt='ko', basefmt='k')
    plt.title('Binary Code')
    plt.xlabel('Bits')
    plt.ylim([-1.5, 1.5])
    plt.yticks([-1, 0, 1])
    plt.xticks(np.arange(0, N+1, 5))
    plt.grid(True)
    
    plt.figure(2)
    plt.plot(tchip * 1e6, chip, 'k', linewidth=1.5)
    plt.xlim([0, tchip[-1] * 1e6])
    plt.ylim([-1.5, 1.5])
    plt.title('Chip')
    plt.yticks([-1, 0, 1])
    plt.xlabel('time (μs)')
    plt.grid(True)
    
    plt.figure(3)
    t = np.arange(len(codedPulse)) / fs
    plt.plot(t * 1e6, codedPulse, 'k', linewidth=1.5)
    plt.title('Coded Excitation Pulse')
    plt.yticks([-1, 0, 1])
    plt.xlabel('time (μs)')
    plt.grid(True)
    
    plt.figure(4)
    f = np.linspace(-1/2, 1/2, M+1)[:-1]
    plt.plot(f, np.abs(C), 'k', linewidth=1.5)
    plt.xticks([-0.5, 0, 0.5], ['-fs/2', '0', 'fs/2'])
    plt.xlabel('Normalized Frequency')
    plt.ylabel('FT Magnitude')
    plt.title('FT of Code')
    plt.xlim([-0.5, 0.5])
    plt.grid(True)
    
    plt.figure(5)
    plt.plot(g, 'k', linewidth=1.5)
    plt.xlim([0, len(g)])
    plt.title('FIR Inverse Filter')
    plt.xlabel('Samples')
    plt.grid(True)
    
    plt.figure(6)
    plt.plot(logCompressedPulse, 'k', linewidth=1.25)
    plt.ylabel('Amplitude (dB)')
    plt.xlabel('Samples')
    plt.title('Compressed Pulse')
    plt.grid(True)
    
    plt.show()