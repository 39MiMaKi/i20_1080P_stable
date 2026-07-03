#!/bin/bash
# 设置 MIPS 工具链环境变量

# 工具链路径
TOOLCHAIN_PATH="/opt/ISVP-T40-1.2.0-20220609/software/sdk/Ingenic-SDK-T40-1.2.0-20220609/resource/toolchain/gcc_720/mips-linux-gnu-ingenic-gcc7.2.0-glibc2.29-fp64/bin"

# 临时添加到 PATH（当前会话有效）
export PATH="$TOOLCHAIN_PATH:$PATH"

# 验证
echo "工具链路径已添加到 PATH"
echo "当前 PATH: $PATH"
echo ""
echo "验证工具链："
which mips-linux-gnu-gcc || echo "未找到 mips-linux-gnu-gcc"
ls -la "$TOOLCHAIN_PATH" | head -5

















