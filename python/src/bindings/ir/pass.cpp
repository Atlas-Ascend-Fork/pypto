/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "bindings/ir/ir_bindings.h"
#include "core/ir_error.h"
#include "interface/plugin/plugin.h"
#include "interface/utils/common.h"
#include "ir/transforms/auto_cv_projection.h"
#include "ir/transforms/ir_property.h"
#include "ir/transforms/pass_context.h"
#include "ir/transforms/passes.h"
#include "ir/transforms/sanitizer_layout.h"
#include "ir/verifier/verification_error.h"
#include "ir/verifier/verifier.h"
#include "passes/block_graph_pass/pgo_vf/pgo_vf_api.h"
#include "pypto_pro/sanitizer/sanitizer_replay.h"

namespace pypto {
namespace ir {

namespace {
const std::shared_ptr<npu::tile_fwk::PluginPassPGOVF>& GetPGOVFPlugin()
{
    static const auto plugin = [&] {
        using namespace npu::tile_fwk;
        auto& manager = PluginManager::GetInstance();
        auto plugins = manager.GetPlugin<PluginPassPGOVF>();
        if (plugins.empty()) {
            INTERNAL_CHECK(manager.AddSharedLibraryPlugin<PluginPassPGOVF>("pgo_vf", "pypto_pass_pgo_vf", kPGOVFVersion,
                                                                           "PGOVFRun"))
                << "Failed to load the PGO VF plugin";
            plugins = manager.GetPlugin<PluginPassPGOVF>();
        }
        return plugins.front();
    }();
    return plugin;
}

namespace san = pypto::sanitizer;

// The wrapper raises its own exception type from the outcome, with the verified findings attached
struct SanitizerScanOutcome {
    san::ScanResult scan;
    bool incomplete = false;
    bool verified = false;
    std::string error;
};

std::vector<san::Bytes> ToBytes(const std::vector<py::bytes>& chunks)
{
    std::vector<san::Bytes> bytes;
    bytes.reserve(chunks.size());
    for (const auto& chunk : chunks) {
        bytes.emplace_back(chunk);
    }
    return bytes;
}

void BindSanitizerLayout(py::module_& m)
{
    m.attr("SANITIZER_RECORD_MAGIC") = kSanitizerRecordMagic;
    m.attr("SANITIZER_REGION_MAGIC") = kSanitizerRegionMagic;
    m.attr("SANITIZER_REGION_HEADER_WORDS") = kSanitizerRegionHeaderWords;
    m.attr("SANITIZER_COMMIT_MARKER_WORDS") = kSanitizerCommitMarkerWords;
    m.attr("SANITIZER_REGION_OVERFLOW") = kSanitizerRegionOverflow;
    m.attr("SANITIZER_HEADER_MAGIC") = static_cast<uint32_t>(SanitizerRegionHeaderField::Magic);
    m.attr("SANITIZER_HEADER_CAPACITY_WORDS") = static_cast<uint32_t>(SanitizerRegionHeaderField::CapacityWords);
    m.attr("SANITIZER_HEADER_ATTEMPTED_RECORDS") = static_cast<uint32_t>(SanitizerRegionHeaderField::AttemptedRecords);
    m.attr("SANITIZER_HEADER_COMMITTED_RECORDS") = static_cast<uint32_t>(SanitizerRegionHeaderField::CommittedRecords);
    m.attr("SANITIZER_HEADER_COMMITTED_WORDS") = static_cast<uint32_t>(SanitizerRegionHeaderField::CommittedWords);
    m.attr("SANITIZER_HEADER_DROPPED_RECORDS") = static_cast<uint32_t>(SanitizerRegionHeaderField::DroppedRecords);
    m.attr("SANITIZER_HEADER_STATE") = static_cast<uint32_t>(SanitizerRegionHeaderField::State);
    m.attr("SANITIZER_HEADER_RESERVED_WORDS") = static_cast<uint32_t>(SanitizerRegionHeaderField::ReservedWords);

    m.def("sanitizer_record_layouts", &SanitizerRecordLayouts,
          "Wire contract per detection: det_id -> (record name, [(field, 'u'|'s')...]).");
}

void BindSanitizerReplay(py::module_& m)
{
    py::class_<san::Finding>(m, "SanitizerFinding", "One confirmed sanitizer diagnostic")
        .def_readonly("kind", &san::Finding::kind)
        .def_readonly("message", &san::Finding::message)
        .def_readonly("location", &san::Finding::location)
        .def_readonly("hint", &san::Finding::hint)
        .def_readonly("level", &san::Finding::level)
        .def_readonly("hits", &san::Finding::hits)
        .def_readonly("group_key", &san::Finding::group_key)
        .def_readonly("stop_kind", &san::Finding::stop_kind);

    py::class_<san::RegionEvidence>(m, "SanitizerRegionEvidence", "What one region's committed prefix proves")
        .def_readonly("region", &san::RegionEvidence::region)
        .def_readonly("status", &san::RegionEvidence::status)
        .def_readonly("valid_records", &san::RegionEvidence::valid_records)
        .def_readonly("attempted_records", &san::RegionEvidence::attempted_records)
        .def_readonly("dropped_records", &san::RegionEvidence::dropped_records)
        .def_readonly("reason", &san::RegionEvidence::reason)
        .def_readonly("valid_words", &san::RegionEvidence::valid_words);

    py::class_<san::RegionHeader>(m, "SanitizerRegionHeader")
        .def_readonly("attempted", &san::RegionHeader::attempted)
        .def_readonly("committed", &san::RegionHeader::committed)
        .def_readonly("committed_words", &san::RegionHeader::committed_words)
        .def_readonly("dropped", &san::RegionHeader::dropped)
        .def_readonly("state", &san::RegionHeader::state)
        .def_readonly("reserved_words", &san::RegionHeader::reserved_words);

    py::class_<SanitizerScanOutcome>(m, "SanitizerScanOutcome")
        .def_property_readonly("findings", [](const SanitizerScanOutcome& outcome) { return outcome.scan.findings; })
        .def_property_readonly("overflow", [](const SanitizerScanOutcome& outcome) { return outcome.scan.overflow; })
        .def_readonly("incomplete", &SanitizerScanOutcome::incomplete)
        .def_readonly("verified", &SanitizerScanOutcome::verified)
        .def_readonly("error", &SanitizerScanOutcome::error);

    m.def(
        "sanitizer_replay_regions",
        [](const std::vector<py::bytes>& region_chunks, const std::string& source_file, bool execution_complete,
           std::optional<uint32_t> max_records) {
            san::ReplayResult result = san::ReplayRegions(ToBytes(region_chunks), source_file, execution_complete,
                                                          max_records);
            return py::make_tuple(std::move(result.findings), std::move(result.evidence));
        },
        py::arg("region_chunks"), py::arg("source_file"), py::arg("execution_complete"),
        py::arg("max_records") = std::nullopt,
        "Decode every region's committed prefix and run all detections.\n"
        "Returns (findings, region evidence). Conclusions that need the end of execution are suppressed for\n"
        "regions that are not complete.");

    m.def(
        "sanitizer_region_header",
        [](const py::bytes& chunk, std::optional<uint32_t> expected_capacity) {
            try {
                return py::object(
                    py::make_tuple(san::ReadRegionHeader(san::Bytes(chunk), expected_capacity), py::str()));
            } catch (const san::ReportError& error) {
                return py::object(py::make_tuple(py::none(), py::str(error.message)));
            }
        },
        py::arg("chunk"), py::arg("expected_capacity") = std::nullopt,
        "Validate one region header. Returns (header, \"\") or (None, reason) when the header cannot be trusted.");

    m.def(
        "sanitizer_decode_records",
        [](const std::vector<py::bytes>& region_chunks, std::optional<uint32_t> max_records) {
            std::vector<py::tuple> records;
            try {
                for (const auto& record : san::DecodeRecords(ToBytes(region_chunks), max_records)) {
                    records.push_back(py::make_tuple(record.region, record.det,
                                                     py::bytes(reinterpret_cast<const char*>(record.words.data()),
                                                               record.words.size() * sizeof(uint32_t))));
                }
            } catch (const san::ReportError& error) {
                throw py::value_error(error.message);
            }
            return records;
        },
        py::arg("region_chunks"), py::arg("max_records") = std::nullopt,
        "Decode the validated prefix of every region into (region, det_id, words) with the record head first.");

    m.def(
        "sanitizer_build_report_file",
        [](const std::vector<py::bytes>& region_chunks, const std::string& path, bool execution_complete) {
            if (!san::BuildReportFile(ToBytes(region_chunks), path, execution_complete)) {
                // The runtime reports an unwritable report as the OSError Python's open() used to raise
                PyErr_SetFromErrnoWithFilename(PyExc_OSError, path.c_str());
                throw py::error_already_set();
            }
        },
        py::arg("region_chunks"), py::arg("path"), py::arg("execution_complete"),
        "Persist committed regions and whether the launch completed.");

    m.def(
        "sanitizer_scan_report_file",
        [](const std::string& path, const std::string& source_file) {
            // Python's own open() raises the FileNotFoundError / IsADirectoryError the runtime used to see
            py::object file = py::module_::import("builtins").attr("open")(path, "rb");
            const py::bytes data(file.attr("read")());
            file.attr("close")();
            SanitizerScanOutcome outcome;
            try {
                outcome.scan = san::ScanReport(san::Bytes(data), source_file);
            } catch (const san::ReportError& error) {
                outcome.incomplete = true;
                outcome.verified = error.verified;
                outcome.error = error.message;
                outcome.scan.findings = std::move(error.findings);
            }
            return outcome;
        },
        py::arg("path"), py::arg("source_file"),
        "Read a committed report or an archived counter-prefixed report. Findings of an incomplete report ride\n"
        "on the outcome next to the error reason.");
}

} // namespace

void BindPasses(py::module_& m)
{
    m.def("project_auto_cv_program", &ProjectAutoCVProgram, py::arg("program"), py::arg("target"),
          "Project one Cube or Vector candidate, returning None if the target has no work.");

    m.def(
        "PGOVFRun",
        [](const ProgramPtr& program, const FunctionPtr& function) {
            ProgramPtr outProgram;
            FunctionPtr outFunction;
            const auto status = GetPGOVFPlugin()->Call(program, function, outProgram, outFunction);
            INTERNAL_CHECK(status == npu::tile_fwk::SUCCESS) << "PGO VF pass failed with status " << status;
            return py::make_tuple(outProgram, outFunction);
        },
        py::arg("program"), py::arg("function"),
        "Run the PGO VF plugin on function, or program when function is None. "
        "Return (out_program, out_function), with the unused output set to None.");

    py::enum_<IRProperty>(m, "IRProperty", "Verifiable IR properties")
        .value("SSAForm", IRProperty::SSAForm, "IR is in SSA form")
        .value("TypeChecked", IRProperty::TypeChecked, "IR has passed type checking")
        .value("NoNestedCalls", IRProperty::NoNestedCalls, "No nested call expressions")
        .value("NormalizedStmtStructure", IRProperty::NormalizedStmtStructure, "Statement structure normalized")
        .value("FlattenedSingleStmt", IRProperty::FlattenedSingleStmt, "Single-statement blocks flattened")
        .value("SplitIncoreOrch", IRProperty::SplitIncoreOrch, "InCore scopes outlined into separate functions")
        .value("HasMemRefs", IRProperty::HasMemRefs, "MemRef objects initialized on variables")
        .value("IncoreBlockOps", IRProperty::IncoreBlockOps, "InCore functions use block ops (tile types, load/store)")
        .value("AllocatedMemoryAddr", IRProperty::AllocatedMemoryAddr,
               "All MemRefs have valid addresses within buffer limits");

    py::class_<IRPropertySet>(m, "IRPropertySet", "A set of IR properties")
        .def(py::init<>(), "Create an empty property set")
        .def("insert", &IRPropertySet::Insert, py::arg("prop"), "Insert a property")
        .def("remove", &IRPropertySet::Remove, py::arg("prop"), "Remove a property")
        .def("contains", &IRPropertySet::Contains, py::arg("prop"), "Check if property is in set")
        .def("contains_all", &IRPropertySet::ContainsAll, py::arg("other"), "Check if set contains all of other")
        .def("union_with", &IRPropertySet::Union, py::arg("other"), "Return union of this and other")
        .def("intersection", &IRPropertySet::Intersection, py::arg("other"), "Return intersection")
        .def("difference", &IRPropertySet::Difference, py::arg("other"), "Return this minus other")
        .def("empty", &IRPropertySet::Empty, "Check if empty")
        .def("to_list", &IRPropertySet::ToVector, "Convert to list of properties")
        .def("__str__", &IRPropertySet::ToString)
        .def("__repr__", &IRPropertySet::ToString)
        .def("__eq__", &IRPropertySet::operator==)
        .def("__ne__", &IRPropertySet::operator!=);

    py::enum_<VerificationMode>(m, "VerificationMode", "Controls when property verification runs")
        .value("NONE", VerificationMode::None, "No automatic verification")
        .value("BEFORE", VerificationMode::Before, "Verify required properties before each pass")
        .value("AFTER", VerificationMode::After, "Verify produced properties after each pass")
        .value("BEFORE_AND_AFTER", VerificationMode::BeforeAndAfter, "Verify both before and after each pass");

    py::enum_<VerificationLevel>(m, "VerificationLevel", "Controls automatic verification in PassPipeline")
        .value("NONE", VerificationLevel::None, "No automatic verification (fastest)")
        .value("BASIC", VerificationLevel::Basic, "Verify lightweight properties once per pipeline (default)");

    m.def(
        "get_verified_properties", []() { return GetVerifiedProperties(); },
        "Get the set of properties automatically verified during compilation");
    m.def("get_default_verification_level", &GetDefaultVerificationLevel,
          "Get the default verification level (from PYPTO_VERIFY_LEVEL env var, default: Basic)");

    py::class_<Pass>(m, "Pass", "Opaque pass object. Do not instantiate directly - use factory functions.")
        .def("__call__", &Pass::operator(), py::arg("program"), "Execute pass on program")
        .def("get_name", &Pass::GetName, "Get the name of the pass")
        .def("get_required_properties", &Pass::GetRequiredProperties, "Get required properties")
        .def("get_produced_properties", &Pass::GetProducedProperties, "Get produced properties")
        .def("get_invalidated_properties", &Pass::GetInvalidatedProperties, "Get invalidated properties")
        .def_static("init_mem_ref", &pass::InitMemRef, "Create a memory reuse pass")
        .def_static("basic_memory_reuse", &pass::BasicMemoryReuse, "Create a basic memory reuse pass")
        .def_static("allocate_memory_addr", &pass::AllocateMemoryAddr, "Create an allocate memory address pass")
        .def_static("outline_incore_scopes", &pass::OutlineIncoreScopes,
                    "Create a pass that outlines InCore scopes into separate functions")
        .def_static("convert_tensor_to_block_ops", &pass::ConvertTensorToBlockOps,
                    "Create a pass that converts tensor ops to block ops in InCore functions")
        .def_static("flatten_call_expr", &pass::FlattenCallExpr, "Create a pass that flattens nested call expressions")
        .def_static("normalize_stmt_structure", &pass::NormalizeStmtStructure,
                    "Create a pass that normalizes statement structure")
        .def_static("flatten_single_stmt", &pass::FlattenSingleStmt,
                    "Create a pass that recursively flattens single-statement blocks")
        .def_static("run_verifier", &pass::RunVerifier, py::arg("disabled_rules") = std::vector<std::string>{},
                    "Create a verifier pass with configurable rules")
        .def_static("aggressive_dce", &pass::AggressiveDCE, "Eliminate dead code")
        .def_static("canonicalize", &pass::Canonicalize, "Canonicalize IR")
        .def_static("infer_token_pass", &pass::InferTokenPass, "Infer token dependencies")
        .def_static("remove_redundant_token_pass", &pass::RemoveRedundantTokenPass,
                    "Remove redundant token dependencies")
        .def_static("merge_stmts_into_if", &pass::MergeStmtsIntoIf, "Merge stmts into if branches")
        .def_static("simplify_symbolic_scalar", &pass::SimplifySymbolicScalar,
                    "Simplify symbolic scalars under their enclosing branch condition")
        .def_static("apply_config_ops", &pass::ApplyConfigOps,
                    "Replay configs and attach each computation segment scope through OP_CONFIG")
        .def_static("create_root_functions", &pass::CreateRootFunctions, "Create root functions from IR")
        .def_static("infer_multi_iter_overlap", &pass::InferMultiIterOverlap,
                    "Mark Function RebuildableMultiIterNoOverlap for assemble-level loop-carried non-overlap")
        .def_static("finalize_dynamic_function", &pass::FinalizeDynamicFunction,
                    "Finalize dynamic functions built from new IR")
        .def_static("litenpu_dynamic_to_static", &pass::LitenpuDynamicToStatic,
                    "Convert device-side (Kirin) dynamic expressions to static (loop unroll)")
        .def_static("allocate_mutex_ids", &pass::AllocateMutexIds, "Allocate AUTO mutex IDs from tile declarations")
        .def_static("validate_target_ops", &pass::ValidateTargetOps, py::arg("target"),
                    py::arg("explicit_sections_only") = false,
                    "Validate target operations, optionally only inside explicit Cube/Vector sections")
        .def_static("validate_aicpu_dtypes", &pass::ValidateAicpuDtypes,
                    "Validate parameter and expression data types in AICPU kernels")
        .def_static(
            "insert_sync", [](int arch) { return pass::InsertSync(static_cast<npu::tile_fwk::NPUArch>(arch)); },
            py::arg("arch") = static_cast<int>(npu::tile_fwk::NPUArch::DAV_UNKNOWN),
            "Insert mutex synchronization from tile bindings (arch selects architecture-specific pipes)")
        .def_static("sanitizer", &pass::Sanitizer,
                    "Create a sanitizer instrumentation pass (stateless; every check value travels in the records)");

    BindSanitizerLayout(m);
    BindSanitizerReplay(m);

    py::class_<PassInstrument, std::shared_ptr<PassInstrument>>(m, "PassInstrument",
                                                                "Abstract base class for pass instrumentation")
        .def("get_name", &PassInstrument::GetName, "Get the name of this instrument");

    py::class_<CallbackInstrument, PassInstrument, std::shared_ptr<CallbackInstrument>>(
        m, "CallbackInstrument", "Instrument that invokes callbacks before/after each pass")
        .def(py::init<CallbackInstrument::Callback, CallbackInstrument::Callback, std::string>(),
             py::arg("before_pass") = nullptr, py::arg("after_pass") = nullptr, py::arg("name") = "CallbackInstrument",
             "Create a callback instrument with optional before/after callbacks");

    py::class_<PassContext>(m, "PassContext",
                            "Context that holds instruments and pass configuration.\n\n"
                            "When active, Pass.__call__ will run the context's instruments\n"
                            "before/after each pass execution. Also controls automatic\n"
                            "verification level for PassPipeline.")
        .def(py::init<std::vector<PassInstrumentPtr>, VerificationLevel>(), py::arg("instruments"),
             py::arg("verification_level") = VerificationLevel::Basic,
             "Create a PassContext with instruments and optional verification level")
        .def("__enter__",
             [](PassContext& self) -> PassContext& {
                 self.EnterContext();
                 return self;
             })
        .def("__exit__", [](PassContext& self, const py::args&) { self.ExitContext(); })
        .def("get_verification_level", &PassContext::GetVerificationLevel,
             "Get the verification level for this context")
        .def("get_instruments", &PassContext::GetInstruments, "Get the instruments registered on this context")
        .def_static("current", &PassContext::Current, py::return_value_policy::reference,
                    "Get the currently active context, or None if no context is active");

    py::class_<PassPipeline>(m, "PassPipeline", "A pipeline of passes executed in sequence")
        .def(py::init<>(), "Create an empty pipeline")
        .def("add_pass", &PassPipeline::AddPass, py::arg("pass_obj"), "Add a pass to the pipeline")
        .def("run", &PassPipeline::Run, py::arg("program"), "Execute all passes in sequence")
        .def("get_pass_names", &PassPipeline::GetPassNames, "Get names of all passes");

    py::enum_<ssa::ErrorType>(m, "SSAErrorType", "SSA verification error types")
        .value("MULTIPLE_ASSIGNMENT", ssa::ErrorType::MULTIPLE_ASSIGNMENT, "Variable assigned more than once")
        .value("NAME_SHADOWING", ssa::ErrorType::NAME_SHADOWING, "Variable name shadows outer scope variable")
        .value("MISSING_YIELD", ssa::ErrorType::MISSING_YIELD, "ForStmt or IfStmt missing required YieldStmt")
        .value("USE_BEFORE_DEF", ssa::ErrorType::USE_BEFORE_DEF,
               "LogicalTensor used before its dominating definition (out of scope)")
        .value("ARITY_MISMATCH", ssa::ErrorType::ARITY_MISMATCH,
               "iter_args/return_vars/yield-or-continue value counts disagree");

    py::enum_<typecheck::ErrorType>(m, "TypeCheckErrorType", "Type checking error types")
        .value("TYPE_KIND_MISMATCH", typecheck::ErrorType::TYPE_KIND_MISMATCH, "Type kind mismatch")
        .value("DTYPE_MISMATCH", typecheck::ErrorType::DTYPE_MISMATCH, "Data type mismatch")
        .value("SHAPE_DIMENSION_MISMATCH", typecheck::ErrorType::SHAPE_DIMENSION_MISMATCH,
               "Shape dimension count mismatch")
        .value("SHAPE_VALUE_MISMATCH", typecheck::ErrorType::SHAPE_VALUE_MISMATCH, "Shape dimension value mismatch")
        .value("SIZE_MISMATCH", typecheck::ErrorType::SIZE_MISMATCH, "Vector size mismatch in control flow")
        .value("IF_CONDITION_MUST_BE_SCALAR", typecheck::ErrorType::IF_CONDITION_MUST_BE_SCALAR,
               "IfStmt condition must be ScalarType")
        .value("FOR_RANGE_MUST_BE_SCALAR", typecheck::ErrorType::FOR_RANGE_MUST_BE_SCALAR,
               "ForStmt range must be ScalarType");

    py::enum_<nested_call::ErrorType>(m, "NestedCallErrorType", "Nested call verification error types")
        .value("CALL_IN_CALL_ARGS", nested_call::ErrorType::CALL_IN_CALL_ARGS,
               "Call expression appears in call arguments")
        .value("CALL_IN_IF_CONDITION", nested_call::ErrorType::CALL_IN_IF_CONDITION,
               "Call expression appears in if condition")
        .value("CALL_IN_FOR_RANGE", nested_call::ErrorType::CALL_IN_FOR_RANGE,
               "Call expression appears in for range (start/stop/step)")
        .value("CALL_IN_BINARY_EXPR", nested_call::ErrorType::CALL_IN_BINARY_EXPR,
               "Call expression appears in binary expression operands")
        .value("CALL_IN_UNARY_EXPR", nested_call::ErrorType::CALL_IN_UNARY_EXPR,
               "Call expression appears in unary expression operand")
        .value("CALL_IN_WHILE_CONDITION", nested_call::ErrorType::CALL_IN_WHILE_CONDITION,
               "Call expression appears in while condition");

    py::enum_<DiagnosticSeverity>(m, "DiagnosticSeverity", "Severity level for diagnostics")
        .value("Error", DiagnosticSeverity::ERROR, "Error that must be fixed")
        .value("Warning", DiagnosticSeverity::WARNING, "Warning that should be reviewed");

    py::class_<Diagnostic>(m, "Diagnostic", "Single diagnostic message from verification")
        .def_readonly("severity", &Diagnostic::severity, "Severity level (Error or Warning)")
        .def_readonly("rule_name", &Diagnostic::ruleName, "Name of the verification rule")
        .def_readonly("error_code", &Diagnostic::errorCode, "Specific error code")
        .def_readonly("message", &Diagnostic::message, "Human-readable error message")
        .def_readonly("span", &Diagnostic::span, "Source location of the issue");

    py::class_<IRVerifier>(m, "IRVerifier",
                           "IR verification system that manages verification rules\n\n"
                           "IRVerifier collects verification rules and applies them to programs.\n"
                           "Rules can be enabled/disabled individually.")
        .def(py::init<>(), "Create an empty verifier with no rules")
        .def_static("create_default", &IRVerifier::CreateDefault,
                    "Create a verifier with default built-in rules (SSAVerify, TypeCheck)")
        .def("enable_rule", &IRVerifier::EnableRule, py::arg("name"), "Enable a previously disabled rule")
        .def("disable_rule", &IRVerifier::DisableRule, py::arg("name"), "Disable a rule")
        .def("is_rule_enabled", &IRVerifier::IsRuleEnabled, py::arg("name"), "Check if a rule is enabled")
        .def("verify", &IRVerifier::Verify, py::arg("program"),
             "Verify a program and collect diagnostics (does not throw)")
        .def("verify_or_throw", &IRVerifier::VerifyOrThrow, py::arg("program"),
             "Verify a program and throw VerificationError if errors are found")
        .def_static("generate_report", &IRVerifier::GenerateReport, py::arg("diagnostics"),
                    "Generate a formatted report from diagnostics");
}
} // namespace ir
} // namespace pypto
