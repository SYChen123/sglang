# Ant runtime 构建（v4.1/h20-dev-release）

本目录移植自 `Theta/sglang_public_tracker`（`3707a057d6`）。运行时继续使用目标分支
`docker/Dockerfile`，保留目标分支的 Python/AOT 依赖版本。Rust 与 router 的构建策略
与 public、`deepseek_v41_support_1017` 对齐：禁用全部 Rust 扩展，安装 router 0.1.9 wheel。

## 依赖与构建环境

- CUDA 13.0.3、x86_64、Python 3.12；Python ABI 与目标运行时一致。
- Torch **2.14.1**、sglang-kernel **0.4.9**、FlashInfer **0.7.1**。
- 版本从目标分支 `python/pyproject.toml` 和 AOT pyproject 读取并校验，不使用源分支的
  kernel 0.4.10，也不使用来源 YAML 中已经失效的 `torch_version` 参数。
- SGLang 构建为 `py3-none-any` 纯 Python wheel。`rust-extensions=[]` 与
  `SGLANG_BUILD_RUST_EXTS=none` 禁用全部 Rust 扩展；空 allowlist 不调用 Cargo metadata。
- 镜像删除 `sgl-model-gateway` checkout，不编译 gateway。安装与 public 相同的
  `sglang_router-0.1.9-py3-none-any.whl`，不再安装源码 bindings 0.3.2 或复制 gateway 二进制。
- 镜像明确使用 Python TreeCore，并设置 `SGLANG_RUST_BUILD_MODE=never`；多模态图片处理的
  `auto` 在缺少 Rust 扩展时回退 PIL。现有服务命令无需额外添加后端开关。
- 内部工具安装使用现有环境生成的 constraints，wheel 覆盖安装使用 `--no-deps`，依赖冲突直接失败。
- 首个参数校验 job 使用 ACI 默认 shell 环境；`build_parameters.py` 兼容 Python 2.7/3，
  不依赖 Python 3.12 镜像。`python_version` 控制后续编译及运行时，不会切换这个 job 的解释器。
  wheel 内容校验仍由编译镜像中的 Python 3.12 执行。

## 完整构建

本地分支为 `v4.1/h20-dev-release`，Theta 远端分支为
`xiaoyuan/v4.1/h20-dev-release`。先把需要构建的提交推送到远端：

```bash
git push Theta v4.1/h20-dev-release:xiaoyuan/v4.1/h20-dev-release
```

手动执行方式：打开 [Theta/SGLang 流水线](https://code.alipay.com/Theta/SGLang/pipelines)，
选择从仓库 YAML 执行，代码分支选择 `xiaoyuan/v4.1/h20-dev-release`，确认待构建的提交，文件选择：

```text
docker/ant/aci/sglang_runtime.aci.yml
```

默认参数已经执行完整镜像构建：

```yaml
build_whl_only: "false"
build_sglang_whl_only: "false"
skip_build_stage: "false"
cuda_version_full: "13.0.3"
python_version: "3.12"
arch: "x86_64"
image_build_target: "framework_final"
hpc_ops_build_jobs: 4
```

`image_build_target` 也可选择 `runtime`。两种目标均使用纯 Python SGLang 与 router 0.1.9，并安装内部
runtime 资产。流水线明确传入 `BRANCH_TYPE=local`，构建所选提交，而不是重新拉社区分支。
runtime YAML 的自动 push/PR 触发规则匹配 `xiaoyuan/v4.1/h20-dev-release`。
自动执行还需要 ACI 中已绑定此 YAML 的流水线；手动执行不依赖自动触发配置。
镜像 tag 为提交短 SHA 加流水线时间戳。

构建步骤：

1. 校验参数、目标依赖版本和 kernel 版本一致性，计算编译镜像缓存 tag。
2. 使用目标分支 `python/sglang/kernels/aot/Dockerfile` 的 `deps` target 构建 kernel 编译环境。
3. `build_wheels.sh` 直接使用 kernel 编译环境，先构建纯 Python SGLang wheel，再编译 kernel，
   不调用会再次启动 Docker 的社区 `build.sh`。检查包名、依赖版本、kernel ABI/CUDA 后缀及 SGLang 纯 Python 标记。
   每次构建使用独立的临时输出目录；发布前要求每个包恰好有一个 wheel，不会从旧 `dist/` 选择产物。
4. 使用目标分支运行时 Dockerfile 构建镜像，校验并直接安装本次 wheel，随后执行原有扫描与镜像同步步骤。

kernel 编译镜像固定 setuptools **77.0.3**，SGLang 的构建声明及任务准备步骤均要求
`setuptools>=77.0.3`，满足 Torch 2.14.1 的依赖要求。SGLang 的打包及依赖检查在 CUDA 编译
前完成，避免编译 kernel 后才发现打包环境不兼容；不更改 Torch、kernel、FlashInfer 等运行依赖版本。

独立 `cmake_builder` stage 安装 CMake **3.31.1** 到 `/opt/cmake`，供原生构建共享，
各使用 stage 将其 `bin` 放在 PATH 首位。
HPC-Ops、MSCCL++ 和 framework 使用同一安装，runtime 也复制完整目录（包括 share/modules）。
该 stage 独立于 Torch，修复 CMake 时不必使 Torch 依赖层缓存失效。
不使用 NGC `/usr/local/bin/cmake` 的 Python 包装入口，避免其与 `/opt/sglang` 虚拟环境混用。

已移除 `Build-Wheel-Build-Image` 与专用 Rust wheel Dockerfile。流水线不会下载 rustup、
Rust 工具链、Cargo crates 或 protoc，也不会调用 Rust 编译器。

ACI 构建环境需能拉取配置的基础镜像、访问包源、GitHub/mirror 和内部制品库，
并具备现有镜像仓库的构建、扫描和同步权限。移植不创建或读取本机凭据。

## 编译日志与缓存

- wheel job 控制台过滤 `ptxas info`，以及各目标架构上 `.multicast::cluster` / `cp.async.bulk{.tensor}`
  的同一条性能 advisory（包括 `sm_90`、`sm_120a`）；其他 warning/error 保留。完整输出保存为 `build_logs`
  artifact 的 `kernel.log` 和 `sglang.log`。每个编译阶段打印耗时及退出状态，日志过滤失败或
  编译失败都会中止任务。失败任务是否发布 artifact 取决于 ACI，日志路径会在开始编译时打印。
- `ANT_BUILD_CACHE_ROOT` 与 YAML 的 `workspaceCachePath` 一致。ccache 默认容量 `10G`，
  使用编译器内容校验和源码根目录路径归一化；不放宽头文件/时间宏校验，也不重置共享缓存计数。
  `cache.log` 保存缓存位置和统计，`ccache-stats.log` 记录本次任务的缓存事件。
- ccache 按实际 Python ABI、Torch、CUDA 工具链和机器架构隔离，不查询 rustc 或 Cargo。
  kernel 编译镜像继续使用内容 hash 的 `deps_tag`；不再生成 `wheel_deps_tag`。
- 镜像内 HPC-Ops、MSCCL++ 继续使用独立的 BuildKit ccache。
  缓存可用性取决于构建节点是否保留对应挂载内容；保留配置不代表某次运行一定命中缓存。
- HPC-Ops 默认 4 路编译，可通过 runtime YAML 的 `hpc_ops_build_jobs` 参数配置为正整数。
  直接使用 `docker/Dockerfile` 时传入 `--build-arg HPC_OPS_BUILD_JOBS=4`。
  构建时替换固定上游版本 `setup.py` 中的 `-j16`，日志打印实际并发；仅设置
  `CMAKE_BUILD_PARALLEL_LEVEL` 不能覆盖它。`max_jobs` / `nvcc_threads` 仍只控制 kernel wheel。
  调整 HPC 并发不改变依赖版本、HPC commit、SM90a 架构或 ccache 配置；fast 路径不编译 HPC。
- 依赖版本和 CUDA 架构覆盖保持原有设置。kernel wheel
  构建显式指定 `uv --python`，确保后端也使用配置的 Python 3.12。

## MSCCL++ 的 IBVerbs 检测

`Theta/sglang_public_tracker`（`cfc9271ce9`）与 `Theta/deepseek_v41_support`（`bd36f7d36f`）
均在 Build-Image 编译 MSCCL++ 前补建 `libibverbs.so -> libibverbs.so.1`。
public 使用 `sglang-v0.10.1`，deepseek_v41_support 使用 `sglang-v0.9.1`；release 继续保留
自己的 **sglang-v0.10.1** 和独立 **10G** BuildKit ccache，Python 包安装缓存改为 pip cache。

`mscclpp_ibverbs.py` 通过 pkg-config、编译器 multiarch 和常见系统库目录定位已安装的库，
检查头文件、库文件及软链接目标，并实际编译、链接一个最小 C++ 程序（不运行、不需要 RDMA 硬件）。
只有验证通过的 `libibverbs.so.1` 才用于补建缺失或失效的开发链接；有效链接保持原样，不覆盖普通文件。
构建日志打印选中的头文件和真实库路径，CMake 显式接收 `IBVERBS_INCLUDE_DIR`、
`IBVERBS_INCLUDE_DIRS`、`IBVERBS_LIB_DIR`、`IBVERBS_LIBRARIES`，并保持 `MSCCLPP_USE_IB=ON`。
找不到可链接的库时在下载、编译 MSCCL++ 前失败，不安装另一版本的 RDMA 包，也不关闭 InfiniBand。

## Build-Image 移植核对

已按上述两个参考提交核对 `base`、Torch 依赖、HPC-Ops、FlashInfer 制品、开发工具、
`framework`、`framework_final`、`runtime` 及 runtime/fast YAML 的 Dockerfile、target 和参数传递。
本轮补齐以下遗漏：

- MSCCL++ 的主仓库之外，dlpack、nlohmann/json、nanobind 使用参考分支的 Gitee 镜像，
  nanobind 的 robin-map 子模块使用 `GITHUB_ARTIFACTORY`。Git URL 重写仅在该 RUN 的进程树中
  生效，CMake FetchContent 和递归子模块均可继承，不修改镜像的全局 Git 配置；上游 tag/commit 不变。
  编译后打印 ccache 统计，不清空缓存或重置计数。
- 两个镜像目标补齐 `CPLUS_INCLUDE_PATH` / `C_INCLUDE_PATH` 的 CUDA/CCCL 搜索路径，
  保留基础镜像已有路径，供运行时 JIT 使用。
- 两个目标均设置 `CURL_CA_BUNDLE` / `REQUESTS_CA_BUNDLE`，实际使用已合并的内部/公共 CA。
  安装内部工具前即完成合并；普通社区构建也保证目标文件存在。两个证书路径指向同一文件时跳过追加。
- 精简 `runtime` 补齐 public 已添加的 `numactl`，与完整镜像的 NUMA 绑定工具保持一致。

以下差异按 release 原有逻辑保留，不从模板覆盖：

| 项目 | release | public | deepseek_v41_support |
| --- | --- | --- | --- |
| FlashInfer | 0.7.1 | 0.7.2 | 0.6.18 |
| Mooncake | 0.3.13.post1 | 0.3.13.post1 | 0.3.13 |
| MSCCL++ tag | sglang-v0.10.1 | sglang-v0.10.1 | sglang-v0.9.1 |
| HPC-Ops commit | ab1a402724 | 1cd332980e | 1cd332980e |

release 继续使用 Python 3.12、Torch 2.14.1、kernel 0.4.9、router 0.1.9、禁用全部 Rust、
原有 NCCL/GDRCopy 版本、HPC 默认 4 路编译、独立原生 CMake 和原有缓存。
不导入参考分支的预编译 HPC/DeepGEMM 缓存、后台 kill 编译进程逻辑或额外插件，
也不覆盖本分支 NumPy/SciPy 等依赖。fast 继续只覆盖经过校验的 wheel，继承完整镜像的配置，
不重新编译 HPC-Ops/MSCCL++，只保留手动触发。

## 下载源与并行下载

Build-Image 的所有 Python 依赖安装统一使用 `python3 -m pip install`，默认源及专用源与
`Theta/sglang_public_tracker`、`Theta/deepseek_v41_support` 的 CUDA 13 路径一致：

| 依赖 | Build-Image 使用的源 |
| --- | --- |
| 普通依赖、sglang-kernel、构建工具、MSCCL++ 的 Python 依赖 | `pip_default_index`，默认 `https://pypi.antfin-inc.com/simple` |
| SGLang/Torch 依赖求解 | 上述默认源，加 `https://repo.huaweicloud.com/pytorch/whl/cu130` 作为额外索引；不回退官方 Torch 索引 |
| Mooncake CUDA 13 | `https://mirrors.pku.edu.cn/pypi/web/simple` |
| FlashInfer cubin/JIT | `https://pypi.antfin-inc.com/simple-dev`；不再回退官方 FlashInfer 源 |
| AI Dynamo | 默认源，加 `https://pypi.nvidia.com/` 额外索引 |
| router、内部 decoder、model-manager 等定向制品 | 保留参考分支的内部制品地址及 release 已有版本 |

Torch **2.14.1** 不在当前华为 cu130 索引中，但内部默认源已列出该版本；pip 会联合两个索引
求解，保持 Torch 的版本锁定，不通过降级来适配镜像源。是否存在所需平台/CUDA 的具体 wheel
仍以 ACI 求解和既有安装前校验为准。

初次安装 `sglang[all]` 时就应用 `runtime-build-constraints.txt` 中的 `python-dateutil<3`，
随后才生成 `/sgl-workspace/constraints.txt`。pandas 3.0.6 的官方要求是 dateutil `>=2.8.2`，
不是 `==3.0.0`；旧构建先选中 dateutil 3.0.0 并冻结，后续 RunAI S3 引入的 botocore 要求
dateutil `<3`，因此无解。仅替换安装器不能解决已经冻结的冲突；该上界从首次求解开始生效，
无需改动 pandas、RunAI 或项目显式依赖版本。工具安装阶段保留冻结约束并启用 pip 的详细日志。

参考分支也有先冻结、后补装 RunAI extras 的结构，但其 pip 不读取项目的 `tool.uv.index`。
release 原来的 uv 会读取该公共 PyPI 配置；当前内部源未列出 dateutil 3.0.0。
源、安装器以及缓存构建时间不同，会使未锁定的传递依赖选择不同。未读取参考分支的历史安装清单，
不能据此断言它们成功构建时的具体版本，也不能将本次冲突直接归因为 SGLang 服务代码的变化。

Python 依赖使用 `/root/.cache/pip` 的 BuildKit 挂载；HPC/MSCCL++ 的 ccache 挂载、容量和 ID
保持不变。uv 仅用于准备 Python/venv，不再安装或解析 Build-Image 的 Python 依赖；venv 中的 pip
先通过标准库 ensurepip 初始化。旧 uv 缓存不删除，但 pip 无法直接复用 uv 格式的包缓存。
首次切换会重建受影响的镜像层，已有 SGLang/kernel wheel 仍可复用，kernel 编译镜像及其缓存不变。

其他下载配置保留：

| YAML 参数 | 默认值及行为 |
| --- | --- |
| `pytorch_index_base` | 仅控制 kernel 编译镜像，默认官方 `https://download.pytorch.org/whl`，与参考分支的 kernel 编译镜像一致；不再传入 Build-Image。 |
| `kernels_hf_endpoint` | 构建期间使用 `https://hf-mirror.com` 获取 kernel lock/cubin，失败后尝试 `https://huggingface.co`；保留原有无匹配 cubin 时的运行时 JIT 回退，不设置镜像运行时的 `HF_ENDPOINT`。 |
| `github_artifactory` / `github_raw_artifactory` | GitHub 仓库与 raw 文件分别配置，HPC-Ops、oh-my-zsh、插件和远端源码路径均使用相应镜像；可分别改回 `github.com` / `raw.githubusercontent.com`。 |

FlashInfer 制品阶段独立于 Torch 依赖阶段并行执行，避免 Python 依赖声明变化后重复等待 Torch
安装。制品仍按目标 FlashInfer 版本和 CUDA 后缀选择，未导入 public 的 HPC-Ops 版本或二进制缓存。
cubin 下载继续使用现有 `kernels` CLI，不额外执行远程助手脚本；不引入硬编码凭据、MITM
代理或 TLS 校验关闭。
镜像节点是否可达、源是否同步及下载速度仍需以实际 ACI 构建为准。

## 只构建 wheel

设置 `build_whl_only: "true"`，镜像构建、扫描及同步阶段会跳过。
只构建 SGLang 时再设置 `build_sglang_whl_only: "true"`；kernel artifact 为 `SKIPPED.txt`，
不会伪造一个空 wheel。此模式不能与完整镜像构建组合使用。

## 使用预编译 wheel

```yaml
skip_build_stage: "true"
build_whl_only: "false"
sglang_whl_url: "https://your-artifact-host/sglang-....whl"
sglang_kernel_whl_url: "https://your-artifact-host/sglang_kernel-....whl"
```

两个 wheel 都必须与本分支匹配。SGLang wheel 必须为纯 Python，拒绝旧的 native Rust wheel。
镜像安装前复用 fast 路径的校验器，检查 Python 3.12/Linux x86_64、Torch 的 CUDA 13.0 构建、
基础依赖、router 0.1.9、kernel ABI/版本及 SGLang 纯 Python 标记，并检查 wheel 的有效直接依赖；
安装使用 `--no-deps`，不重新解析依赖。不兼容的 wheel 直接失败，不回退到源码编译。
直接使用 `docker/Dockerfile` 时，`SGLANG_CURRENT_WHL` 控制是否跳过 SGLang editable 构建；
仅提供 `SGLANG_KERNEL_CURRENT_WHL` 时执行纯 Python editable 安装，然后安装指定 kernel wheel。
此模式仍运行 artifact job 下载、校验并重新发布 wheel，因此后续镜像阶段不会引用被跳过任务的输出。
编译环境镜像步骤仍执行，已存在的相同 tag 会复用。

如果只有 Dockerfile 或构建脚本发生变化，现有 SGLang 与 kernel wheel 都可在校验通过后复用，
不必重新打包 SGLang。将两个完整原始下载链接填入参数；不要提交签名 URL，不要粘贴 Markdown
括号或将 `&` 转义成 `\&`。URL 过期后需要从制品库获取新链接。

## 复用 kernel，只重新打包 SGLang 并构建镜像

仍选择 `sglang_runtime.aci.yml`，使用以下参数：

```yaml
skip_build_stage: "false"
build_whl_only: "false"
build_sglang_whl_only: "false"
sglang_whl_url: ""
sglang_kernel_whl_url: "https://your-artifact-host/sglang_kernel-0.4.9+cu130-cp310-abi3-manylinux2014_x86_64.whl"
```

任务先打包当前提交的 SGLang，再下载、校验并重新发布已有 kernel wheel，跳过 kernel 的 CUDA
编译及重命名，随后继续 Build-Image。`build_sglang_whl_only` 保持 false，因为完整镜像仍需要
实际的 kernel artifact；true 仅用于前述只发布 SGLang wheel 的模式。
此方式跳过 sglang-kernel 编译；镜像内 HPC-Ops、MSCCL++ 等构建仍按原逻辑及缓存执行。

## Fast 镜像更新

fast YAML 不声明任何自动触发器，只保留手动执行。
使用 `docker/ant/aci/sglang_fast.aci.yml`。必须明确设置 `runtime_base_image_tag`，使用本分支
按本次无 Rust 策略完整重建的镜像；旧 gateway 0.3.2 镜像会被拒绝。至少提供一个 wheel URL。
`Dockerfile.fast` 会检查基础镜像的 Python/平台、Torch CUDA 版本、Torch/kernel/FlashInfer/router
版本，并将待安装 wheel 的 `Requires-Python`、有效 `Requires-Dist` 与覆盖后的环境逐项比对。
检查包括 `sglang[all]` 展开的本包 extras；仅更新 kernel 时也检查基础镜像中现有 SGLang 的需求。
有缺包或版本冲突会在 pip 安装前失败。不会通过安装依赖来改变基础镜像。
它不重新解析依赖，不更改 NumPy/NCCL，不替换 router 0.1.9，不编译 Rust。

```yaml
runtime_base_image: "reg.docker.alibaba-inc.com/sglang/deepep-base"
runtime_base_image_tag: "已成功完成全量构建且依赖匹配的镜像tag"
sglang_whl_url: "https://your-artifact-host/sglang-new-py3-none-any.whl"
sglang_kernel_whl_url: "" # 留空保留基础镜像中的 kernel；也可填入匹配的 kernel wheel
```

fast 不构建 SGLang wheel、HPC-Ops 或其他基础依赖，也不能用裸 NGC/CUDA 镜像替代完整 release
镜像。若完整 Build-Image 尚未成功，应先用 runtime YAML 的两个 wheel 复用模式完成基础镜像，
再将产出的 tag 用于后续 fast 更新。元数据检查不能替代实际模型的 GPU 运行验证。

## 内部组件与社区构建

`docker/Dockerfile` 增加可选的 `RUNTIME_BASE_IMAGE`，默认仍为原来的 NVIDIA CUDA 镜像。
内部安装由 `INSTALL_ANT_RUNTIME=1` 开启，ACI 自动传入，社区构建默认关闭。
内部安装包括 xruntime **2.0.9** / runtime-llm **2.0.3**、日志和 `/opt/conda` 兼容路径、
CUDA compat 初始化、model-manager、modctl、ossutil、内部 decoder 和辅助工具。
`sglang-router` 使用与 public 相同的内部预构建 **0.1.9** wheel。
runtime target 直接复用 framework_final 已安装的 router，不再构建或复制 gateway 二进制。
不会复制来源分支的 DeepGEMM 二进制缓存，以免与目标分支 kernel 实现不匹配。

`Dockerfile.compile`、`Dockerfile.deepep`、`Dockerfile.s2`、`Dockerfile.torch2.6` 和其他辅助文件
保留为历史构建示例，不被本页两条流水线使用。旧示例中的签名下载链接已改为显式 build args。
