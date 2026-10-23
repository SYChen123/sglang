# AIS 二次构建

`Dockerfile.ais` 基于已成功构建的 release 镜像添加 AIS 环境，不修改 ACI 的
`docker/Dockerfile`、runtime/fast YAML，也不重新编译 CUDA kernel。

在 AIS 编辑器中使用本文件的内容作为二次构建 Dockerfile。构建上下文必须包含平台
提供的 `lib/`，包括 `pai-extension/`、`script/install-dumb-init.sh`、
`config/nginx.conf`、`theia-ide/.aistudio/`。该目录不在 SGLang 仓库中。

默认底座为 `reg.docker.alibaba-inc.com/sglang/deepep-base:3aa2c1dc-20261022164159`；
更换成品镜像时修改首行 `BASE_IMAGE` 参数。若在本地有 AIS 构建包，也可以执行：

```bash
docker build -f /path/to/sglang/docker/ant/Dockerfile.ais \
  --build-arg BASE_IMAGE=reg.docker.alibaba-inc.com/sglang/deepep-base:3aa2c1dc-20261022164159 \
  -t sglang-ais:local /path/to/ais-build-context
```

需要支持 Dockerfile heredoc 和 cache mount 的 BuildKit。构建时需能访问内部制品、
pip/npm 源和所配置的 Ubuntu apt 源。

## 与 Ubuntu 示例对齐

- 按已审阅的 Ubuntu `install-third-common.sh` 包列表直接用 apt 安装 nginx、OpenSSL、
  libsecret、NFS 等，再显式复制平台 nginx 配置；以 root 执行，避免 sudo 丢弃非交互设置。
  保留平台 dumb-init 安装脚本和 `/pai-extension` 启动资产。
- apt 安装 Node/npm，使用内部 npm registry；不调用 RPM/tnvm 的 `install-node.sh`。
- apt 源替换同时支持 `sources.list` 与 `ubuntu.sources`，保留底座发行版和其他仓库，
  不执行全量系统升级、不替换 `/bin/sh`。
- 配置时区、有效 locale、中文字体、AIS Notebook/SDK、Libro LSP、Jupyter 环境变量，
  复制隐藏配置文件时不使用可能匹配失败的 `mv` glob。
- 保留包扫描使用的 yum/rpm 兼容入口、历史记录文件和禁止 SSH 密码登录的配置。
  兼容入口不支持安装 RPM 软件。

Ubuntu 脚本包按审阅时的 SHA256 固定校验，防止同名归档变化后静默执行另一版本。
如果上游更新归档，需要重新审阅后修改 `AIS_UBUNTU_SHA256`。

平台脚本可能将 dumb-init 安装到 `/init-bin/dumb-init`；本文件将 `/init-bin` 加入
构建及运行时 PATH，验证实际解析路径并执行 `--version`，不替换平台提供的二进制。
系统安装步骤输出 `[ais]` 标记及失败阶段。nginx 配置必须非空；容器构建中
`policy-rc.d denied execution of start` 本身不表示 apt 安装失败。

## Python 环境

| 用途 | 环境 | 调用方式 |
| --- | --- | --- |
| AIS SDK、Notebook 服务、Libro | 独立 `/opt/aistudio`，Python 3.12 | 默认 `python`/`python3`/`pip`、AIS 命令入口 |
| SGLang、Torch、CUDA kernel | 原有 `/opt/sglang`，Python 3.12 | `sglang serve ...` 或 `with-engine` 入口 |
| AIS Notebook 单元格 | `/opt/aistudio` | 选择 `AIS (Python 3.12)` 内核 |
| 推理 Notebook 单元格 | `/opt/sglang` | 选择 `SGLang (Python 3.12)` 内核 |

平台默认 Python/pip 和 `VIRTUAL_ENV` 指向 AIS，供 Notebook 启动和默认 Python 包扫描
发现实际安装的 `libro-server`、`jupyter-server`、`notebook`。前一版仅通过命令包装器
选择 AIS、默认 Python 仍指向推理环境，导致默认扫描看不到 Notebook 服务包。
只有实际安装的 `aistudio*`、`libro*`、`jupyter*` 命令生成 AIS 包装入口；
其子进程同样使用 AIS 的 Python。命名内核为 `aistudio` 和 `sglang`，不覆盖 `python3` 内核。
AIS 安装与入口还清除继承的 pip target/prefix/user 配置，避免安装目录被重定向到引擎。

WebIDE 可能把 PATH 重设为系统目录。为此，`/usr/local/bin` 提供 `sglang`、AIS 命令、
`modelhub` 及默认 Python/pip 的稳定入口；Bash 初始化脚本再恢复 Python、CMake、CUDA
工具路径，并尊重显式选择的推理环境或用户虚拟环境。这些入口不依赖 WebIDE 保留镜像 PATH。

`modelhub` 保持 release 的 `aistudio-modelhub==0.0.0.6`，在 AIS 环境中安装及运行。
该工具仍导入 `pkg_resources`，因此仅 AIS 环境约束 `setuptools>=77.0.3,<82`；
推理环境的 setuptools 版本保留。旧 `/opt/sglang/bin/modelhub` 也转到同一 AIS 入口，
兼容硬编码 CLI 路径的脚本。构建会检查 `pkg_resources` 确实来自 AIS。

`sglang` 包装入口恢复推理环境的 PATH 和 `VIRTUAL_ENV`，移除继承的 AIS Python/
动态库路径，并禁止通过 `BASH_ENV` 加载 AIS 配置。对于从 AIS 进程启动的其他推理命令，使用：

```bash
/opt/ais-tools/with-engine /opt/sglang/bin/python3 -m sglang.launch_server ...
```

不在全局 `.bashrc` 中加载 AIS 的 `PYTHONPATH`。为支持推理 Notebook，向推理环境补充
`ipykernel>=6.29`，安装时使用原环境全部包的精确版本约束，禁止替换已有包版本。
如果内核依赖无法与原环境共存，构建会失败。两个命名内核分别通过 `with-ais`、
`with-engine` 启动，避免继承 Notebook 服务的另一套 Python 搜索路径。

AIS 终端可以直接沿用原来的环境变量和 `sglang serve ...` 命令，包装器会调用原推理环境。
Notebook 的 Python 单元格使用所选内核的解释器；切换内核后用下面的代码核对：

```python
import sys
print(sys.executable)  # 推理内核应为 /opt/sglang/bin/python3
import sglang
```

`!source .../activate` 不会切换正在运行的 Notebook Python 内核。只需启动推理服务时，
AIS 内核中也可以用 `!sglang serve ...`，命令仍由推理环境执行。

不执行 Ubuntu 示例的 `install-base.sh`，不重装 Miniconda，不更改 `/opt/conda`。
审阅发现 SDK 脚本仍固定 pandas 1.0.0、tfplus、penrose 和 ALPS；Notebook 脚本也固定
旧 Notebook/MarkupSafe。这里将 AIS SDK 与 Notebook 包放在独立环境内共同解析，
使用 `Jinja2>=3.1.4`、`MarkupSafe>=2.0.1`，不安装与 SGLang 无关的 TensorFlow/ALPS 扩展。
使用 Ubuntu 示例的 bootstrap/Libro 接入流程，不再运行旧稿的重复 `ais-installer install full`。

按用户提供的平台兼容规则，Jinja2 3.x 配合 MarkupSafe 3.0.4 属于允许范围；平台已知的
MarkupSafe 版本误报不通过降级到 1.x 规避。最终构建输出默认 Python 能看到的服务包版本，
并检查 AIS 包依赖与 Jinja2/MarkupSafe 下限。如果扫描器固定使用 `/opt/conda` 或其他解释器，
应确认其扫描路径；`/opt/conda` 仍保留底座对推理环境的兼容链接。

任何 apt/平台安装前保存原有推理包版本、模块来源、Python 搜索路径及已安装 CUDA/RDMA
系统包版本；最后逐项确认未缺失、版本和来源未变。AIS 环境必须通过 `pip check`；
推理环境比较安装前后的 `pip check`，拒绝新增冲突，保留原镜像已有的显式 CUDA 依赖覆盖策略。
AIS 解析得到的版本保存在 `/opt/ais-build/ais-requirements.txt`。

Dockerfile 内嵌 Python 的来源如下：安全解包、环境快照与验证、命令入口隔离均为本项目
新增的标准库辅助代码；`venv`、`pip`、`ipykernel` 命令来自 Python/Jupyter；SDK 包名和
Notebook 配置来自已审阅的 Ubuntu 安装脚本。字体配置直接复用原 Ubuntu 脚本。

AIS 的 `lib/` 启动资产未包含在仓库中，完整安装和平台启动仍需在 AIS 构建环境验证。
若启动脚本硬编码 Python 路径，应分别选择上表的解释器，不要覆盖推理环境的依赖。
