#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ============================================================================
# PyPTO 上库前本地预检 (15 分钟版)
#
# 目标: 15 分钟内跑完, 尽量提前拦截 CI 门禁(ut.sh)会拦的 UT 错误。
#
# 设计取舍 (对照 CI):
#   - 只跑 gnu(Release) 增量编译 + 变更模块 UT      (~3min)   对应 make_gnu_*
#   - Python 变更模块 UT                           (~4-6min)  对应 Py3_ninja
#   - costmodel 仿真 UT                            (~1min)    对应 Py3_ninja_simulation
#   - clang/ASan 超出预算(quick 不跑)、覆盖率本地不统计, 均留给 CI (对应 Cpp_make_clang / 覆盖率)
#   - 900s 总预算守卫: 剩余时间不足时跳过靠后阶段并明确告警
#
# 用法:
#   bash tools/scripts/pre_commit_check.sh          # 15 分钟针对性预检(默认)
#   bash tools/scripts/pre_commit_check.sh --full   # 全量: gnu+clang/ASan+Python, 不限时
#
# 环境变量(自动探测失败时手动指定):
#   ASCEND_HOME_PATH         CANN 安装路径
#   PTO_TILE_LIB_CODE_PATH   pto-isa 路径: 源码目录或 CANN 安装后的 ${ASCEND_HOME_PATH}/<arch>-linux
#   PYPTO_THIRD_PARTY_PATH   三方库路径 (json/libboundscheck 源码目录或 tar.gz)
#   PYPTO_UPSTREAM_URL       canonical 仓库 URL (默认 https://gitcode.com/cann/pypto.git)
#   TIME_BUDGET              总预算秒数, 默认 900
#   JOB_NUM                  并行编译任务数, 默认 16 (--full 默认 32)
#   PY_JOB_NUM               Python UT 并行度, 默认 16
#   CASE_TIMEOUT             单用例超时秒数, 默认 300
#   PY3                      Python 解释器, 需装 torch/torch_npu/pytest 等依赖, 默认 python3
# ============================================================================

set -u

WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p /tmp/opencode
TMP_DIR="$(mktemp -d /tmp/opencode/pre_commit_check.XXXXXX)"
PR_FILELIST="${TMP_DIR}/pr_filelist.txt"

PY3="${PY3:-python3}"
JOB_NUM_EXPLICIT=0
[[ -n "${JOB_NUM:-}" ]] && JOB_NUM_EXPLICIT=1
JOB_NUM="${JOB_NUM:-16}"
PY_JOB_NUM="${PY_JOB_NUM:-16}"  # Python UT 并行度(与 CI Py3_ninja 对齐)
CASE_TIMEOUT="${CASE_TIMEOUT:-300}"  # 单用例超时(秒)
PY_DEFAULT_MODULES="ds_v32:interface:ir:operation:operator:pypto_pro:simulator"

FULL=0
TIME_BUDGET="${TIME_BUDGET:-900}"
START_TS=$(date +%s)
# 各阶段预估耗时(秒), 用于预算守卫
EST_GNU=300
EST_PY=240
EST_SIM=60

CANN_HOME="${ASCEND_HOME_PATH:-}"
PTO_ISA_PATH="${PTO_TILE_LIB_CODE_PATH:-}"
THIRD_PARTY_PATH="${PYPTO_THIRD_PARTY_PATH:-}"
PYPTO_UPSTREAM_URL="${PYPTO_UPSTREAM_URL:-https://gitcode.com/cann/pypto.git}"

log_info() { printf '\033[32m[INFO]\033[0m %s\n' "$*"; }
log_warn() { printf '\033[33m[WARN]\033[0m %s\n' "$*"; }
log_error() { printf '\033[31m[ERROR]\033[0m %s\n' "$*"; }

show_help() {
    sed -n '23,36p' "${BASH_SOURCE[0]}"
    exit 0
}

elapsed() { echo $(( $(date +%s) - START_TS )); }

# 预算守卫: 剩余时间不足则跳过该阶段 (--full 不限时)
budget_allow() {
    [[ "${FULL}" == "1" ]] && return 0
    local remain=$(( TIME_BUDGET - $(elapsed) ))
    if (( remain < $1 )); then
        log_warn "已用 $(elapsed)s, 剩余 ${remain}s 不足(预估 $1s), 跳过该阶段, 完整验证请跑 CI 或 --full。"
        return 1
    fi
    return 0
}

# quick 模式给单阶段加硬超时: 预算守卫只能在阶段开始前跳过, 无法打断阶段内的卡死
# (例如 pytest 用例挂起)。--full 保持不限时。
run_with_stage_timeout() {
    local desc="$1"; shift
    if [[ "${FULL}" == "1" ]]; then
        "$@"
        return $?
    fi
    local remain=$(( TIME_BUDGET - $(elapsed) ))
    (( remain < 1 )) && remain=1
    timeout --signal=INT --kill-after=30 "${remain}" "$@"
    local rc=$?
    if (( rc == 124 || rc == 137 )); then
        log_error "${desc} 超出剩余预算 (${remain}s) 被终止, 请提高 TIME_BUDGET、拆分验证或使用 --full。"
    fi
    return "${rc}"
}

# ---------------------------------------------------------------------------
# 环境探测与检查
# ---------------------------------------------------------------------------
# 三方库目录判定: 支持已解压的 json/ 或 lib_cache/, 也支持 prepare_env.sh
# 只下载 tar.gz 的场景 (cann-cmake 可直接消费目录下的源码包)。
third_party_dir_ok() {
    local d="$1" has_json=0 has_bounds=0
    [[ -d "$d/json" || -d "$d/lib_cache/json" ]] && has_json=1
    compgen -G "$d/json-*.tar.gz" >/dev/null 2>&1 && has_json=1
    [[ -d "$d/libboundscheck" || -d "$d/libc_sec" || -d "$d/securec" || -d "$d/lib_cache/csec" || -d "$d/lib_cache/libc_sec" ]] && has_bounds=1
    compgen -G "$d/libboundscheck-*.tar.gz" >/dev/null 2>&1 && has_bounds=1
    (( has_json == 1 && has_bounds == 1 ))
}

auto_detect_env() {
    [[ -z "${CANN_HOME}" ]] && for d in /usr/local/Ascend/cann-*; do
        [[ -d "$d/bin" ]] && CANN_HOME="$d" && break
    done
    # 自动探测 CANN 内置的 pto-isa（与 CI 安装方式一致）
    [[ -z "${PTO_ISA_PATH}" ]] && [[ -n "${CANN_HOME}" ]] && for d in "${CANN_HOME}/aarch64-linux" "${CANN_HOME}/x86_64-linux"; do
        [[ -d "${d}/include/pto" ]] && PTO_ISA_PATH="${d}" && break
    done
    [[ -z "${THIRD_PARTY_PATH}" ]] && for d in "${WORKSPACE}"/../pypto_3rd_lib_path "${WORKSPACE}"/../pypto_download/third_party_packages; do
        third_party_dir_ok "$d" && THIRD_PARTY_PATH="$d" && break
    done
}

check_env() {
    local ok=1
    [[ -n "${CANN_HOME}" && -f "${CANN_HOME}/bin/setenv.bash" ]] \
        || { log_error "CANN 未找到, 请设置 ASCEND_HOME_PATH。"; ok=0; }
    [[ -n "${PTO_ISA_PATH}" && -d "${PTO_ISA_PATH}/include/pto" ]] \
        || { log_error "pto-isa 未找到 (PTO_TILE_LIB_CODE_PATH), kernel 编译依赖。"; ok=0; }
    [[ -n "${THIRD_PARTY_PATH}" ]] || log_warn "未探测到三方库 (PYPTO_THIRD_PARTY_PATH), 离线环境需指定。"
    command -v gcc >/dev/null 2>&1 && command -v g++ >/dev/null 2>&1 \
        || { log_error "gcc/g++ 未安装。"; ok=0; }
    command -v ninja >/dev/null 2>&1 || log_warn "ninja 未安装 (Python UT 需要)。"
    command -v "${PY3}" >/dev/null 2>&1 || { log_error "${PY3} 未找到。"; ok=0; }
    local entry py_deps_ok=1
    for entry in torch torch_npu pytest xdist pytest_forked; do
        "${PY3}" -c "import ${entry}" >/dev/null 2>&1 \
            || { log_error "Python 依赖缺失: ${entry} (可用 PY3=/path/to/python 指定已装依赖的解释器)"; ok=0; py_deps_ok=0; }
    done
    if (( py_deps_ok )); then
        # 仿真 UT 依赖 torch_npu 的确定性等级接口, 版本过旧会失败, 提前给出明确提示
        "${PY3}" -c "import torch_npu.npu as n; getattr(n, '_get_deterministic_level')" >/dev/null 2>&1 \
            || log_warn "当前 torch_npu 缺少 npu._get_deterministic_level, 仿真 UT 可能失败, 请使用与仓库/CANN 匹配的 torch_npu。"
    fi
    if [[ "${FULL}" == "1" ]]; then
        command -v clang >/dev/null 2>&1 && command -v clang++ >/dev/null 2>&1 \
            || { log_error "clang 未安装 (--full 需要)。"; ok=0; }
    fi
    return $((1 - ok))
}

# ---------------------------------------------------------------------------
# 变更识别与模块映射
# ---------------------------------------------------------------------------
# 尽量同步远程基线到最新, 避免本地基线过期导致 diff 过大
fetch_base() {
    local base="$1" remote="" branch=""
    # 通过 canonical URL 拉取的临时 ref 已在 setup_canonical_base 中维护
    [[ "${base}" == refs/* ]] && return 0
    [[ "${base}" =~ ^([^/]+)/(.+)$ ]] || return 0
    remote="${BASH_REMATCH[1]}"
    branch="${BASH_REMATCH[2]}"
    git -C "${WORKSPACE}" rev-parse --verify "${remote}/${branch}" >/dev/null 2>&1 || return 0
    if git -C "${WORKSPACE}" fetch --no-tags "${remote}" "${branch}" >/dev/null 2>&1; then
        log_info "已同步基线 ${base} 到最新"
    else
        log_warn "无法拉取 ${base}, 使用本地缓存, 可能过期。"
    fi
}

# 没有 upstream remote 时, 从 canonical URL 拉取最新 master 到临时 ref,
# 避免 fork 的 origin/master 过期, 同时不污染用户的 remote 配置
setup_canonical_base() {
    git -C "${WORKSPACE}" rev-parse --verify "upstream/master" >/dev/null 2>&1 && return 0
    if git -C "${WORKSPACE}" fetch --no-tags "${PYPTO_UPSTREAM_URL}" "master:refs/precommit/pypto-upstream-master" >/dev/null 2>&1; then
        return 0
    fi
    return 0
}

detect_base() {
    local default_branch ref
    default_branch="$(git -C "${WORKSPACE}" rev-parse --abbrev-ref 'origin/HEAD' 2>/dev/null | sed 's|^origin/||')"
    # 优先使用上游仓库 (upstream/master) 作为基线, 避免 fork 的 origin/master 过期导致误判
    # 若无 upstream remote, 则使用从 canonical URL 拉取的临时 ref
    for ref in "upstream/master" "refs/precommit/pypto-upstream-master" "origin/${default_branch}" "origin/master" "origin/main" "${default_branch}" "master" "main" "HEAD~1"; do
        [[ -n "${ref}" ]] || continue
        git -C "${WORKSPACE}" rev-parse --verify "${ref}" >/dev/null 2>&1 && { echo "${ref}"; return; }
    done
    echo "HEAD~1"
}

# 输出: HAS_CPP HAS_PY UT_MODULES PY_MODULES
HAS_CPP=0; HAS_PY=0; UT_MODULES=""; PY_MODULES=""

add_mod() {  # $1=当前列表 $2=新模块
    case ":$1:" in *":$2:"*) echo "$1" ;; *) echo "${1}${1:+:}$2" ;; esac
}

analyze_changes() {
    git -C "${WORKSPACE}" rev-parse --is-inside-work-tree >/dev/null 2>&1 || { log_error "非 git 仓库"; return 1; }
    local base raw_cnt unique_cnt uncommitted unique_commits f mod

    # 先确保有一个最新的上游基线可用 (upstream/master 优先, 否则从 canonical URL 拉取临时 ref)
    setup_canonical_base
    base="$(detect_base)"
    fetch_base "${base}"

    # 原始提交数 (含 cherry-pick/merge 的他人提交)
    raw_cnt="$(git -C "${WORKSPACE}" rev-list --count --right-only --no-merges "${base}...HEAD" 2>/dev/null || echo 0)"
    # 排除与基线 patch 相同的提交后, 真正属于本 PR 的提交数
    unique_cnt="$(git -C "${WORKSPACE}" rev-list --count --cherry-pick --right-only --no-merges "${base}...HEAD" 2>/dev/null || echo 0)"
    uncommitted="$(git -C "${WORKSPACE}" status --porcelain 2>/dev/null)"

    # 只取本 PR 真正引入的 commit 所改动的文件, 避免过期基线或 cherry-pick 导致误判
    unique_commits="$(git -C "${WORKSPACE}" log --cherry-pick --right-only --no-merges --pretty=format:%H "${base}...HEAD" 2>/dev/null)"
    local raw_filelist="${TMP_DIR}/pr_filelist.raw"
    : > "${raw_filelist}"
    if [[ -n "${unique_commits}" ]]; then
        if ! echo "${unique_commits}" | git -C "${WORKSPACE}" diff-tree --stdin --no-commit-id --name-only -r >> "${raw_filelist}" 2>/dev/null; then
            log_error "git diff-tree 失败, 无法识别变更文件。"
            return 1
        fi
    fi
    # 未提交改动 (已暂存 + 未暂存)
    if ! git -C "${WORKSPACE}" diff --name-only HEAD >> "${raw_filelist}" 2>/dev/null; then
        log_error "git diff 失败, 无法识别变更文件。"
        return 1
    fi
    # 未跟踪文件
    if ! git -C "${WORKSPACE}" ls-files --others --exclude-standard >> "${raw_filelist}" 2>/dev/null; then
        log_error "git ls-files 失败, 无法识别变更文件。"
        return 1
    fi
    sort -u "${raw_filelist}" > "${PR_FILELIST}" || { log_error "变更文件列表生成失败。"; return 1; }

    log_info "变更基线: ${base} | 本 PR commit 数: ${unique_cnt} (原始 ${raw_cnt}) | 未提交: $([[ -n "${uncommitted}" ]] && echo 是 || echo 否)"
    if (( raw_cnt > unique_cnt + 5 )); then
        log_warn "分支历史包含大量非本 PR 的提交 (cherry-pick/merge 他人代码), 建议先 rebase 到 ${base}。"
    fi

    while read -r f; do
        [[ -z "${f}" ]] && continue
        case "${f}" in
            framework/*)
                HAS_CPP=1
                case "${f}" in
                    framework/src/machine/*|framework/src/adapter/*|framework/src/cann_host_runtime/*|framework/src/platform/*) mod="machine" ;;
                    framework/src/cost_model/*)  mod="simulation" ;;
                    framework/src/passes/*)      mod="passes" ;;
                    framework/src/interface/*|framework/include/*|framework/src/utils/*) mod="interface" ;;
                    framework/src/codegen/*)     mod="codegen" ;;
                    framework/tests/ut/*)        mod="${f#framework/tests/ut/}"; mod="${mod%%/*}"; [[ "${mod}" == "utils" ]] && mod="interface" ;;
                    *)                           mod="" ;;
                esac
                [[ -n "${mod}" ]] && UT_MODULES="$(add_mod "${UT_MODULES}" "${mod}")"
                ;;
            python/*)
                HAS_PY=1
                case "${f}" in
                    python/pypto_pro/*|python/src/bindings/pypto_pro/*)             mod="pypto_pro" ;;
                    python/src/bindings/ir/*|python/pypto/pil/*|python/pypto/ir.py) mod="ir" ;;
                    python/pypto/frontend/*)                                        mod="interpreter" ;;
                    python/pypto/op/*|python/pypto/operation.py)                    mod="operation" ;;
                    python/pypto/operator.py)                                       mod="operator" ;;
                    python/tests/ut/*)
                        mod="${f#python/tests/ut/}"; mod="${mod%%/*}"
                        [[ "${mod}" == "simulator" ]] && mod="interface"
                        [[ "${mod}" == "kirin" ]] && mod=""  # kirin 被 --ignore 跳过
                        ;;
                    python/pypto/*) mod="interface" ;;
                    *)              mod="" ;;
                esac
                [[ -n "${mod}" ]] && PY_MODULES="$(add_mod "${PY_MODULES}" "${mod}")"
                ;;
        esac
    done < "${PR_FILELIST}"
    [[ "${HAS_CPP}" == "1" && -z "${UT_MODULES}" ]] && UT_MODULES="interface"
    return 0
}

# ---------------------------------------------------------------------------
# UT 任务
# ---------------------------------------------------------------------------
# 嵌入 Python 的用例 (如 online calculator) 依赖与 PY3 一致的 python3-config 和
# CONDA_PREFIX; 未激活 conda 环境时会链到其它 Python 导致 runner 异常。按 PY3 的
# base_prefix 自动对齐 PATH/CONDA_PREFIX (venv 会回溯到其基础环境)。
align_python_env() {
    local base rest
    base="$("${PY3}" -c 'import sys; print(sys.base_prefix)' 2>/dev/null)" || return 0
    [[ -n "${base}" && -d "${base}/bin" ]] || return 0
    # 必须放到 PATH 最前 (环境里可能已有该路径但不在首位), 否则 python3-config 仍会解析到其它 Python
    rest=":${PATH}:"
    rest="${rest//":${base}/bin:"/:}"
    rest="${rest#:}"
    rest="${rest%:}"
    export PATH="${base}/bin${rest:+:${rest}}"
    [[ -d "${base}/conda-meta" ]] && export CONDA_PREFIX="${base}"
    return 0
}

# source setenv.bash 会把 ${CANN_HOME}/python/site-packages 加入 PYTHONPATH;
# 若 CANN 自带已安装的 pypto, 会遮蔽本次 --editable 构建的仓库源码, 导致 UT
# 实际测的是旧包。这里把仓库 python/ 前置, 保证测试当前代码。
use_repo_pypto() {
    # 与 align_python_env 同理: 仓库路径可能已存在但不在首位, 必须移到最前才能覆盖 CANN 自带 pypto
    local rest=":${PYTHONPATH:-}:"
    rest="${rest//":${WORKSPACE}/python:"/:}"
    rest="${rest#:}"
    rest="${rest%:}"
    export PYTHONPATH="${WORKSPACE}/python${rest:+:${rest}}"
}

need_cpp_clean() {
    # 返回 0 表示需要 --clean 重配置
    # 情况: 缓存是 Ninja(与 C++ Makefiles 冲突)、遗留 Python 前端开关、gcc<->clang 切换、
    #       UT 模块列表变化(旧模块的 Link 库会残留在 CMake 缓存中, 导致链接失败)
    local cache="${WORKSPACE}/build/CMakeCache.txt" cxx="" cached_modules=""
    [[ -f "${cache}" ]] || return 1
    grep -qE '^(CMAKE_GENERATOR:INTERNAL=Ninja|ENABLE_FEATURE_PYTHON_FRONT_END:BOOL=ON)' "${cache}" && return 0
    cxx="$(grep -aE '^CMAKE_CXX_COMPILER:[A-Z]*=' "${cache}" | head -1 | cut -d= -f2)"
    [[ -n "${cxx}" && "${cxx}" == *clang* ]] && return 0
    cached_modules="$(grep -aE '^ENABLE_UTEST_MODULE:[A-Z]*=' "${cache}" | head -1 | cut -d= -f2)"
    [[ -n "${cached_modules}" && "${cached_modules}" != "${UT_MODULES}" ]] && return 0
    # 首次启用编译依赖检查时必须重编译: 该检查是库目标的 POST_BUILD 钩子,
    # 库未重建就不会触发分析。
    grep -qE '^ENABLE_COMPILE_DEPENDENCY_CHECK:BOOL=ON' "${cache}" || return 0
    return 1
}

run_gnu() {
    local clean_flag=""
    if [[ "${FULL}" == "1" ]] || need_cpp_clean; then
        clean_flag="--clean"
        [[ "${FULL}" == "0" ]] && log_warn "构建缓存不兼容需重编译 (有 ccache 较快), 首次全量编译可能超出 ${TIME_BUDGET}s 预算。"
    fi
    log_info ">>> gnu UT (Release/gcc, 模块: ${UT_MODULES}, 编译依赖检查)"
    "${PY3}" build_ci.py ${clean_flag} --frontend=cpp --build_type=Release --utest \
        --compile_dependency_check \
        --case_execute_timeout=${CASE_TIMEOUT} --utest_module="${UT_MODULES}" \
        --changed_files="${PR_FILELIST}" --cann_3rd_lib_path="${THIRD_PARTY_PATH}" \
        --job_num="${JOB_NUM}" --target=tile_fwk_utest
}

run_clang() {
    # 仅 --full; 对应 CI Cpp_make_clang。本地跳过 perf 门禁计时用例(ASan 下会超时且计时无意义),
    # 计时验证由 gnu/Release 阶段覆盖, ASan 阶段只做内存安全检查。
    log_info ">>> clang UT (Debug/clang+ASan, 模块: ${UT_MODULES}, 跳过 perf 门禁用例)"
    # 用 gtest 的 GTEST_FILTER 环境变量跳过 perf 门禁计时用例: 执行器列用例(--gtest_list_tests)会遵守该变量,
    # 真正跑用例时的 --gtest_filter 命令行参数优先级更高, 不受影响。
    local saved_gtest_filter="${GTEST_FILTER:-}"
    export GTEST_FILTER="${CLANG_GTEST_FILTER:-*-*PerfGuard*:*RunTimeLimit*}"
    "${PY3}" build_ci.py --clean --frontend=cpp --build_type=Debug --utest \
        --case_execute_timeout=${CASE_TIMEOUT} --utest_module="${UT_MODULES}" --clang --asan \
        --cann_3rd_lib_path="${THIRD_PARTY_PATH}" \
        --job_num="${JOB_NUM}" --target=tile_fwk_utest
    local rc=$?
    if [[ -n "${saved_gtest_filter}" ]]; then
        export GTEST_FILTER="${saved_gtest_filter}"
    else
        unset GTEST_FILTER
    fi
    return "${rc}"
}

run_py() {
    # py3 用 Ninja 生成器, 与 gnu/clang 的 Makefiles 共用 build/ 会冲突, 必须 --clean 重配置
    local modules="${PY_MODULES:-${PY_DEFAULT_MODULES}}"
    log_info ">>> Python UT (模块: ${modules})"
    # 与 CI Py3_ninja 对齐: --utest=ON + --utest_module 只跑指定模块;
    # 不能把路径直接传给 --utest, 否则会覆盖模块过滤并重复拼接同一路径。
    use_repo_pypto
    rm -rf "${WORKSPACE}/output"
    run_with_stage_timeout "Python UT" "${PY3}" build_ci.py --clean --generator=Ninja \
        --utest=ON \
        --py_abi=37 --case_execute_timeout=${CASE_TIMEOUT} \
        --changed_files="${PR_FILELIST}" --cann_3rd_lib_path="${THIRD_PARTY_PATH}" \
        --job_num="${PY_JOB_NUM}" --verbose --editable --no_isolation \
        --utest_module="${modules}"
}

run_sim() {
    log_info ">>> costmodel 仿真 UT"
    # 仿真 UT 目前只认 ./output；若外部设置了 ASCEND_WORK_PATH 会被框架重定向到 $ASCEND_WORK_PATH/pypto，
    # 导致测试 assert 失败。因此临时取消该变量，仿真结束后再恢复。
    local saved_ascend_work_path="${ASCEND_WORK_PATH:-}"
    unset ASCEND_WORK_PATH
    use_repo_pypto
    rm -rf "${WORKSPACE}/output"
    run_with_stage_timeout "仿真 UT" "${PY3}" python/tests/ut/simulator/costmodel_cpu_swimlane.py
    local rc=$?
    if [[ -n "${saved_ascend_work_path}" ]]; then
        export ASCEND_WORK_PATH="${saved_ascend_work_path}"
    fi
    return "${rc}"
}

# ---------------------------------------------------------------------------
# 覆盖率说明 (仅 --full)
# 本地不统计覆盖率: gen_coverage.py --increment 与 CI 的 get_ai_inc_cov.py(addlcov)
# 是两套独立实现, 增量覆盖率(diff 基线/行级计算/阈值/过滤规则)无法保证与 CI 一致,
# 覆盖率门禁统一由 CI 兜底。
# ---------------------------------------------------------------------------
check_cov() {
    [[ "${FULL}" == "1" ]] || return 0
    log_warn "本地预检不统计覆盖率: 本地 gen_coverage.py --increment 与 CI 的 get_ai_inc_cov.py(addlcov)"
    log_warn "是两套独立实现, 增量覆盖率(diff 基线/行级计算/阈值/过滤规则)无法保证与 CI 一致, 覆盖率门禁由 CI 兜底。"
    return 0
}

# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
main() {
    local dry_run=0
    case "${1:-}" in
        --full) FULL=1 ;;
        --dry-run) dry_run=1 ;;
        -h|--help) show_help ;;
        "") : ;;
        *) log_error "未知参数: $1"; show_help ;;
    esac

    cd "${WORKSPACE}" || exit 1
    log_info "工作目录: ${WORKSPACE} | 模式: $([[ "${FULL}" == "1" ]] && echo full || echo "quick(预算 ${TIME_BUDGET}s)")"

    if [[ "${dry_run}" == "1" ]]; then
        analyze_changes || exit 1
        log_info "HAS_CPP=${HAS_CPP} HAS_PY=${HAS_PY}"
        log_info "UT_MODULES=${UT_MODULES:-<无>}"
        log_info "PY_MODULES=${PY_MODULES:-<无>}"
        exit 0
    fi

    auto_detect_env
    check_env || { log_error "环境自检未通过, 请先修复。"; exit 1; }
    source "${CANN_HOME}/bin/setenv.bash"
    # 所有阶段（含 C++ 内嵌 Python 用例）都使用与 PY3 一致的解释器环境
    align_python_env

    analyze_changes || exit 1
    if [[ "${FULL}" != "1" && ! -s "${PR_FILELIST}" ]]; then
        log_info "未检测到变更, 跳过全部 UT。耗时 $(elapsed)s。"
        exit 0
    fi
    if [[ "${FULL}" != "1" && "${HAS_CPP}" == "0" && "${HAS_PY}" == "0" ]]; then
        log_info "仅文档/配置变更, 跳过全部 UT。耗时 $(elapsed)s。"
        exit 0
    fi

    # --full 模式下跑全量模块, 与 CI 的 gnu/clang 模块范围对齐, 不依赖文件变更; quick 模式仍只跑变更模块
    if [[ "${FULL}" == "1" ]]; then
        HAS_CPP=1
        HAS_PY=1
        UT_MODULES="machine:simulation:passes:interface:codegen:operator"
        PY_MODULES="ds_v32:interface:ir:operation:operator:pypto_pro:simulator"
        if [[ "${JOB_NUM_EXPLICIT}" == "0" ]]; then
            JOB_NUM=32
        fi
    fi

    local rc
    if [[ "${HAS_CPP}" == "1" ]] && budget_allow "${EST_GNU}"; then
        run_gnu; rc=$?
        [[ "${rc}" != "0" ]] && { log_error "gnu UT 失败。"; exit 1; }
    fi
    CLANG_FAILED=0
    if [[ "${FULL}" == "1" && "${HAS_CPP}" == "1" ]]; then
        run_clang; rc=$?
        if [[ "${rc}" != "0" ]]; then
            CLANG_FAILED=1
            log_warn "clang UT 失败: 可能存在真正的 ASan 内存错误(perf 门禁用例已跳过), 请查看上方日志人工确认。"
        fi
    fi
    if [[ "${HAS_PY}" == "1" ]] && budget_allow "${EST_PY}"; then
        run_py; rc=$?
        [[ "${rc}" != "0" ]] && { log_error "Python UT 失败。"; exit 1; }
    fi
    if [[ "${HAS_PY}" == "1" ]] && budget_allow "${EST_SIM}"; then
        run_sim; rc=$?
        [[ "${rc}" != "0" ]] && { log_error "仿真 UT 失败。"; exit 1; }
    fi

    check_cov

    echo ""
    log_info "=============================================="
    if [[ "${CLANG_FAILED}" == "1" ]]; then
        log_error "clang/ASan 阶段存在失败(可能为真实 ASan 内存错误), 请查看上方日志修复后重新提交。"
        log_info "=============================================="
        exit 1
    fi
    log_info "全部检查通过 (耗时 $(elapsed)s), 可以提交 PR。"
    [[ "${FULL}" == "0" ]] && log_info "注: clang/ASan 由 CI 兜底, 合入前可手动 --full; 覆盖率门禁始终由 CI 兜底。"
    log_info "=============================================="
    exit 0
}

main "$@"
