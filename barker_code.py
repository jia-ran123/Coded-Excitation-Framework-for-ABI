import math  # 用于生成NaN，替代MATLAB的NaN

def genBarkerCode(N):
    """
    Generate a binary Barker code sequence satisfying the
    ideal autocorrelation property that the sidelobes are no higher than 1/N.

    INPUT:
        N: Length of Barker code to generate. If invalid length is given,
            NaN is returned. Valid lengths include 3, 5, 7, 11, 13 (原注释标注的有效长度).
    OUTPUT: 
        code: 列表形式的行向量（对应MATLAB行向量），元素为1/-1；
              若N=4返回[1,1,1,-1,0]（原MATLAB代码的特殊处理）；
              不支持的长度返回NaN。
    """
    if N == 2:
        code = [1, -1]
    elif N == 3:
        code = [1, 1, -1]
    elif N == 4:
        # 原MATLAB代码此处返回长度为5的向量，保留该逻辑
        code = [1, 1, 1, -1, 0]
    elif N == 5:
        code = [1, 1, 1, -1, 1]
    elif N == 7:
        code = [1, 1, 1, -1, -1, 1, -1]
    elif N == 11:
        code = [1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1]
    elif N == 13:
        code = [1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1]
    else:
        print('Unsupported length!')
        code = math.nan  # 替代MATLAB的NaN，无需依赖numpy
    
    return code