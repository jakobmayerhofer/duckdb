#include "duckdb.hpp"
#include "duckdb/common/allocator.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/storage/buffer_manager.hpp"
#include "duckdb/storage/umbra_buffer_allocator.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#elif defined(__linux__)
#include <sys/resource.h>
#include <unistd.h>
#endif

using namespace duckdb;

namespace {

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;

using Clock = std::chrono::steady_clock;

//===--------------------------------------------------------------------===//
// String / option helpers
//===--------------------------------------------------------------------===//

std::string Trim(const std::string &input) {
	idx_t start = 0;
	idx_t end = input.size();
	while (start < end && std::isspace(static_cast<unsigned char>(input[start]))) {
		start++;
	}
	while (end > start && std::isspace(static_cast<unsigned char>(input[end - 1]))) {
		end--;
	}
	return input.substr(start, end - start);
}

std::string ToLower(std::string input) {
	for (char &c : input) {
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	}
	return input;
}

std::vector<std::string> SplitCsv(const std::string &input) {
	std::vector<std::string> result;
	if (Trim(input).empty()) {
		return result;
	}
	size_t start = 0;
	while (start <= input.size()) {
		size_t comma = input.find(',', start);
		if (comma == std::string::npos) {
			result.push_back(input.substr(start));
			break;
		}
		result.push_back(input.substr(start, comma - start));
		start = comma + 1;
	}
	return result;
}

std::string Join(const std::vector<std::string> &parts, const std::string &separator) {
	std::ostringstream oss;
	for (size_t i = 0; i < parts.size(); i++) {
		if (i > 0) {
			oss << separator;
		}
		oss << parts[i];
	}
	return oss.str();
}

std::string SanitizeOneLine(const std::string &input) {
	std::string result;
	result.reserve(input.size());
	for (char c : input) {
		if (c == '\n' || c == '\r' || c == '\t') {
			result += ' ';
		} else {
			result += c;
		}
	}
	return result;
}

bool ParseU64Digits(const std::string &input, uint64_t &out) {
	if (input.empty()) {
		return false;
	}
	uint64_t value = 0;
	for (char c : input) {
		if (c < '0' || c > '9') {
			return false;
		}
		const uint64_t digit = static_cast<uint64_t>(c - '0');
		if (value > (UINT64_MAX - digit) / 10) {
			return false;
		}
		value = value * 10 + digit;
	}
	out = value;
	return true;
}

bool ParseSizeValue(const std::string &input, bool allow_auto, uint64_t &out, std::string &err) {
	const std::string s = Trim(input);
	const std::string lower = ToLower(s);
	if (allow_auto && (lower == "auto" || lower == "0")) {
		out = 0;
		return true;
	}
	if (s.empty()) {
		err = "empty size value";
		return false;
	}
	size_t pos = 0;
	while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
		pos++;
	}
	if (pos == 0) {
		err = "invalid size '" + input + "'";
		return false;
	}
	uint64_t number = 0;
	if (!ParseU64Digits(s.substr(0, pos), number)) {
		err = "invalid size number in '" + input + "'";
		return false;
	}
	const std::string suffix = ToLower(Trim(s.substr(pos)));
	uint64_t multiplier = 1;
	if (suffix.empty() || suffix == "b") {
		multiplier = 1;
	} else if (suffix == "k" || suffix == "kb" || suffix == "kib") {
		multiplier = kKiB;
	} else if (suffix == "m" || suffix == "mb" || suffix == "mib") {
		multiplier = kMiB;
	} else if (suffix == "g" || suffix == "gb" || suffix == "gib") {
		multiplier = kMiB * kKiB;
	} else if (suffix == "t" || suffix == "tb" || suffix == "tib") {
		multiplier = kMiB * kMiB;
	} else {
		err = "unknown size suffix '" + suffix + "' in '" + input + "'";
		return false;
	}
	if (number > UINT64_MAX / multiplier) {
		err = "size overflow in '" + input + "'";
		return false;
	}
	out = number * multiplier;
	if (!allow_auto && out == 0) {
		err = "size must be > 0";
		return false;
	}
	return true;
}

bool ParseU64Option(const std::string &input, const std::string &name, uint64_t &out, std::string &err) {
	const std::string s = Trim(input);
	if (!ParseU64Digits(s, out)) {
		err = "invalid value for " + name + ": '" + input + "'";
		return false;
	}
	return true;
}

bool ParseDoubleValue(const std::string &input, double &out, std::string &err) {
	const std::string s = Trim(input);
	if (s.empty()) {
		err = "empty number";
		return false;
	}
	errno = 0;
	char *end = nullptr;
	const double value = std::strtod(s.c_str(), &end);
	if (end == s.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(value)) {
		err = "invalid number '" + input + "'";
		return false;
	}
	out = value;
	return true;
}

bool ParseModeList(const std::string &input, std::vector<std::string> &modes, std::string &err) {
	modes.clear();
	auto add_mode = [&modes](const std::string &mode) {
		if (std::find(modes.begin(), modes.end(), mode) == modes.end()) {
			modes.push_back(mode);
		}
	};
	std::vector<std::string> tokens = SplitCsv(input);
	if (tokens.empty()) {
		err = "empty mode list";
		return false;
	}
	for (const auto &raw : tokens) {
		const std::string token = ToLower(Trim(raw));
		if (token.empty()) {
			err = "empty mode entry";
			return false;
		}
		if (token == "all") {
			add_mode("baseline");
			add_mode("umbra");
		} else if (token == "baseline" || token == "umbra") {
			add_mode(token);
		} else {
			err = "unknown mode '" + raw + "'";
			return false;
		}
	}
	if (modes.empty()) {
		err = "no modes selected";
		return false;
	}
	return true;
}

struct WorkloadSelection {
	bool sql = false;
	bool tpch = false;
	bool ssb = false;
	bool tpcds = false;
	bool job = false;
	bool clickbench = false;
	std::string label;
};

bool ParseWorkloadList(const std::string &input, WorkloadSelection &out, std::string &err) {
	out = WorkloadSelection();
	std::vector<std::string> tokens = SplitCsv(input);
	if (tokens.empty()) {
		err = "empty workload list";
		return false;
	}
	for (const auto &raw : tokens) {
		const std::string token = ToLower(Trim(raw));
		if (token.empty()) {
			err = "empty workload entry";
			return false;
		}
		if (token == "all") {
			out.sql = true;
			out.tpch = true;
			out.ssb = true;
			out.tpcds = true;
			out.job = true;
			out.clickbench = true;
		} else if (token == "sql") {
			out.sql = true;
		} else if (token == "tpch") {
			out.tpch = true;
		} else if (token == "ssb") {
			out.ssb = true;
		} else if (token == "tpcds") {
			out.tpcds = true;
		} else if (token == "job") {
			out.job = true;
		} else if (token == "clickbench") {
			out.clickbench = true;
		} else if (token == "bench") {
			out.ssb = true;
			out.tpcds = true;
			out.job = true;
			out.clickbench = true;
		} else {
			err = "unknown workload '" + raw + "'";
			return false;
		}
	}
	if (!out.sql && !out.tpch && !out.ssb && !out.tpcds && !out.job && !out.clickbench) {
		err = "no workload selected";
		return false;
	}
	if (out.sql && out.tpch && out.ssb && out.tpcds && out.job && out.clickbench) {
		out.label = "all";
	} else if (!out.sql && !out.tpch && out.ssb && out.tpcds && out.job && out.clickbench) {
		out.label = "bench";
	} else {
		std::vector<std::string> parts;
		if (out.sql) {
			parts.push_back("sql");
		}
		if (out.tpch) {
			parts.push_back("tpch");
		}
		if (out.ssb) {
			parts.push_back("ssb");
		}
		if (out.tpcds) {
			parts.push_back("tpcds");
		}
		if (out.job) {
			parts.push_back("job");
		}
		if (out.clickbench) {
			parts.push_back("clickbench");
		}
		out.label = Join(parts, ",");
	}
	return true;
}

struct QuerySelection {
	bool specified = false;
	bool all = false;
	std::vector<int> list;
};

bool ParseQueryList(const std::string &input, QuerySelection &out, std::string &err) {
	out = QuerySelection();
	out.specified = true;
	if (ToLower(Trim(input)) == "all") {
		out.all = true;
		return true;
	}
	std::vector<std::string> tokens = SplitCsv(input);
	if (tokens.empty()) {
		err = "empty queries list";
		return false;
	}
	for (const auto &raw : tokens) {
		const std::string token = Trim(raw);
		if (token.empty()) {
			err = "empty query number";
			return false;
		}
		uint64_t value = 0;
		if (!ParseU64Digits(token, value) || value < 1 || value > 1000000ULL) {
			err = "query number must be a positive integer: '" + raw + "'";
			return false;
		}
		const int query_nr = static_cast<int>(value);
		if (std::find(out.list.begin(), out.list.end(), query_nr) == out.list.end()) {
			out.list.push_back(query_nr);
		}
	}
	if (out.list.empty()) {
		err = "no queries selected";
		return false;
	}
	return true;
}

std::vector<int> ResolveQueries(const QuerySelection &selection, int available_count, const std::vector<int> &tpch_default,
                                const std::string &benchmark_name, std::string &err) {
	std::vector<int> result;
	if (!selection.specified) {
		if (!tpch_default.empty()) {
			result = tpch_default;
		} else {
			for (int q = 1; q <= available_count; q++) {
				result.push_back(q);
			}
		}
		return result;
	}
	if (selection.all) {
		for (int q = 1; q <= available_count; q++) {
			result.push_back(q);
		}
		return result;
	}
	for (int q : selection.list) {
		if (q < 1 || q > available_count) {
			err = benchmark_name + " query number must be in 1.." + std::to_string(available_count) + ": " +
			      std::to_string(q);
			return {};
		}
		result.push_back(q);
	}
	return result;
}

std::string JoinQueryList(const std::vector<int> &queries) {
	std::vector<std::string> parts;
	parts.reserve(queries.size());
	for (int query : queries) {
		parts.push_back(std::to_string(query));
	}
	return Join(parts, ",");
}


//===--------------------------------------------------------------------===//
// Benchmark options
//===--------------------------------------------------------------------===//

struct BenchOptions {
	std::vector<std::string> modes = {"baseline", "umbra"};
	uint64_t arena_size = 0; // 0 = auto (arena_percent of memory_limit)
	double arena_percent = 40.0; // arena percentage of memory_limit when arena_size == 0
	uint64_t umbra_page_size = 0; // 0 = MemoryBuffer default (64 KiB)
	idx_t threads = 32;
	uint64_t sql_iterations = 1;
	WorkloadSelection workloads = {true, false, false, false, false, false, "sql"};
	double tpch_sf = 0.1;
	QuerySelection queries;
	uint64_t tpch_iterations = 1;
	std::string data_dir = "/tmp/scope1_bench_run";
	double tpcds_sf = 1.0;
	uint64_t bench_iterations = 1;
	uint64_t bench_warmup = 0;
	bool has_max_memory = false;
	uint64_t max_memory = 0;
	std::string temp_directory;
	bool has_max_temp_size = false;
	uint64_t max_temp_size = 0;
	std::string extension_directory;
	bool allow_unsigned_extensions = false;
	bool tracking_stats = false;
	//! Profiling hooks: pause after setup/warmup until FILE.go appears, and report query-phase CPU time.
	std::string profile_ready_file;
	bool profile_cpu_stats = false;
};

void WaitForProfileGo(const BenchOptions &opt) {
	if (opt.profile_ready_file.empty()) {
		return;
	}
	const std::string go_file = opt.profile_ready_file + ".go";
	{
		std::ofstream ready(opt.profile_ready_file, std::ios::trunc);
		if (!ready) {
			throw std::runtime_error("cannot write profile ready file: " + opt.profile_ready_file);
		}
		ready << "ready\n";
		ready.flush();
	}
	const auto wait_start = Clock::now();
	while (!std::filesystem::exists(go_file)) {
		const double waited_ms = std::chrono::duration<double, std::milli>(Clock::now() - wait_start).count();
		if (waited_ms > 120000.0) {
			throw std::runtime_error("timed out waiting for profile go file: " + go_file);
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(2));
	}
}

bool ApplyCli(int argc, char **argv, BenchOptions &opt, std::string &err) {
	for (int i = 1; i < argc; i++) {
		std::string arg = argv[i];
		if (arg == "--help" || arg == "-h") {
			continue;
		}
		if (arg.empty() || arg.rfind("--", 0) != 0) {
			err = "unexpected argument '" + arg + "'";
			return false;
		}
		std::string key;
		std::string value;
		const size_t eq = arg.find('=');
		if (eq != std::string::npos) {
			key = arg.substr(2, eq - 2);
			value = arg.substr(eq + 1);
		} else {
			key = arg.substr(2);
			for (char &c : key) {
				if (c == '_') {
					c = '-';
				}
			}
			if (key == "allow-unsigned-extensions") {
				opt.allow_unsigned_extensions = true;
				continue;
			}
			if (key == "tracking-stats") {
				opt.tracking_stats = true;
				continue;
			}
			if (key == "profile-cpu-stats") {
				opt.profile_cpu_stats = true;
				continue;
			}
			if (i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0) {
				err = "missing value for --" + key;
				return false;
			}
			value = argv[++i];
		}
		for (char &c : key) {
			if (c == '_') {
				c = '-';
			}
		}
		if (key == "allow-unsigned-extensions") {
			const std::string lower = ToLower(Trim(value));
			opt.allow_unsigned_extensions = (lower == "1" || lower == "true" || lower == "yes" || lower == "on");
			continue;
		}
		if (key == "tracking-stats") {
			const std::string lower = ToLower(Trim(value));
			opt.tracking_stats = (lower == "1" || lower == "true" || lower == "yes" || lower == "on");
			continue;
		}
		if (key == "profile-cpu-stats") {
			const std::string lower = ToLower(Trim(value));
			opt.profile_cpu_stats = (lower == "1" || lower == "true" || lower == "yes" || lower == "on");
			continue;
		}
		if (key == "mode") {
			if (!ParseModeList(value, opt.modes, err)) {
				return false;
			}
		} else if (key == "arena-size") {
			if (!ParseSizeValue(value, true, opt.arena_size, err)) {
				return false;
			}
		} else if (key == "arena-percent") {
			if (!ParseDoubleValue(value, opt.arena_percent, err)) {
				return false;
			}
		} else if (key == "umbra-page-size") {
			if (!ParseSizeValue(value, true, opt.umbra_page_size, err)) {
				return false;
			}
		} else if (key == "threads") {
			uint64_t parsed = 0;
			if (!ParseU64Option(value, "--threads", parsed, err)) {
				return false;
			}
			if (parsed < 1) {
				err = "--threads must be >= 1";
				return false;
			}
			opt.threads = static_cast<idx_t>(parsed);
		} else if (key == "sql-iterations") {
			if (!ParseU64Option(value, "--sql-iterations", opt.sql_iterations, err)) {
				return false;
			}
		} else if (key == "workload") {
			if (!ParseWorkloadList(value, opt.workloads, err)) {
				return false;
			}
		} else if (key == "tpch-sf") {
			if (!ParseDoubleValue(value, opt.tpch_sf, err)) {
				return false;
			}
		} else if (key == "queries" || key == "bench-queries") {
			if (!ParseQueryList(value, opt.queries, err)) {
				return false;
			}
		} else if (key == "tpch-iterations") {
			if (!ParseU64Option(value, "--tpch-iterations", opt.tpch_iterations, err)) {
				return false;
			}
		} else if (key == "data-dir") {
			opt.data_dir = value;
		} else if (key == "tpcds-sf") {
			if (!ParseDoubleValue(value, opt.tpcds_sf, err)) {
				return false;
			}
		} else if (key == "bench-iterations") {
			if (!ParseU64Option(value, "--bench-iterations", opt.bench_iterations, err)) {
				return false;
			}
		} else if (key == "bench-warmup") {
			if (!ParseU64Option(value, "--bench-warmup", opt.bench_warmup, err)) {
				return false;
			}
		} else if (key == "max-memory") {
			uint64_t parsed = 0;
			if (!ParseSizeValue(value, true, parsed, err)) {
				return false;
			}
			opt.has_max_memory = parsed != 0;
			opt.max_memory = parsed;
		} else if (key == "temp-dir") {
			opt.temp_directory = value;
		} else if (key == "max-temp-size") {
			uint64_t parsed = 0;
			if (!ParseSizeValue(value, true, parsed, err)) {
				return false;
			}
			opt.has_max_temp_size = parsed != 0;
			opt.max_temp_size = parsed;
		} else if (key == "extension-directory") {
			opt.extension_directory = value;
		} else if (key == "profile-ready-file") {
			opt.profile_ready_file = value;
		} else {
			err = "unknown option --" + key;
			return false;
		}
	}
	return true;
}

bool ValidateOptions(const BenchOptions &opt, std::string &err) {
	if (opt.modes.empty()) {
		err = "no mode selected";
		return false;
	}
	if (opt.threads < 1) {
		err = "threads must be >= 1";
		return false;
	}
	if (!(opt.arena_percent > 0.0) || opt.arena_percent > 100.0) {
		err = "arena-percent must be in (0, 100]";
		return false;
	}
	if (opt.workloads.label.empty()) {
		err = "no workload selected";
		return false;
	}
	if (opt.workloads.tpch) {
		if (opt.queries.specified && !opt.queries.all) {
			for (int q : opt.queries.list) {
				if (q < 1 || q > 22) {
					err = "TPC-H query number must be in 1..22: " + std::to_string(q);
					return false;
				}
			}
		}
	}
	if (!(opt.tpch_sf > 0) || !std::isfinite(opt.tpch_sf)) {
		err = "tpch-sf must be > 0";
		return false;
	}
	if (opt.tpch_iterations == 0) {
		err = "tpch-iterations must be >= 1";
		return false;
	}
	if (opt.bench_iterations == 0) {
		err = "bench-iterations must be >= 1";
		return false;
	}
	if (!(opt.tpcds_sf > 0) || !std::isfinite(opt.tpcds_sf)) {
		err = "tpcds-sf must be > 0";
		return false;
	}
	return true;
}

void PrintUsage(const char *program) {
	std::cout << "Usage: " << program << " [options]\n"
	          << "\n"
	          << "A/B benchmark harness for the opt-in Umbra MemoryBuffer + MemoryRegion arena backing of\n"
	          << "DuckDB's BufferAllocator. Each selected mode runs sequentially against a fresh in-memory\n"
	          << "database under the same workload. Flags accept '--key value' or '--key=value'.\n"
	          << "\n"
	          << "Options:\n"
	          << "  --mode M            baseline | umbra | all (default: baseline,umbra; comma list allowed)\n"
	          << "                       baseline: enable_umbra_buffer_allocator=false\n"
	          << "                       umbra:    lazy-budgeted arena with query-scoped MemoryRegions;\n"
	          << "                                 strict OOM errors, no fallback\n"
	          << "  --arena-size SIZE   Umbra arena size, bytes with optional K/M/G/KiB/MiB/GiB suffix;\n"
	          << "                      0 or 'auto' = --arena-percent of memory_limit (default: 0)\n"
	          << "  --arena-percent P   arena percentage of total memory_limit when --arena-size is auto\n"
	          << "                      (default: 40.0, valid range (0, 100])\n"
	          << "  --threads N         SQL 'SET threads = N' and worker thread count (default: 32)\n"
	          << "  --sql-iterations N  Repetitions of the synthetic SQL query set (default: 1)\n"
	          << "  --workload W        sql | tpch | ssb | tpcds | job | clickbench | bench | all\n"
	          << "                      (default: sql; comma list allowed; 'bench' = ssb+tpcds+job+clickbench;\n"
	          << "                       'all' = sql+tpch+bench)\n"
	          << "  --tpch-sf SF        TPC-H scale factor for dbgen (default: 0.1; e.g. 1)\n"
	          << "  --tpcds-sf SF       TPC-DS scale factor for dsdgen (default: 1)\n"
	          << "  --queries LIST      Comma-separated query numbers subset, or 'all'. Defaults: TPC-H\n"
	          << "                      1,3,6,14; external suites all queries\n"
	          << "  --bench-queries LIST Alias for --queries\n"
	          << "  --tpch-iterations N Repetitions of the TPC-H query list after one dbgen (default: 1)\n"
	          << "  --bench-iterations N Repetitions of an external benchmark's query list (default: 1)\n"
	          << "  --bench-warmup N    Unmeasured warmup passes over an external benchmark's query list (default: 0)\n"
	          << "  --data-dir DIR      Data directory for ssb/job/clickbench (default: /tmp/scope1_bench_run);\n"
	          << "                      expects DIR/<bench>/setup.sql and DIR/<bench>/queries/*.sql\n"
	          << "  --max-memory SIZE   Optional config.options.maximum_memory (default: DuckDB default)\n"
	          << "  --temp-dir DIR      Temporary directory for spilling (default: none / in-memory)\n"
	          << "  --max-temp-size SIZE Maximum temp directory size (default: DuckDB default 90% disk)\n"
	          << "  --extension-directory DIR  Directory to load DuckDB extensions from (default: DuckDB default)\n"
	          << "  --allow-unsigned-extensions  Allow unsigned extensions (only applied when\n"
	          << "                      --extension-directory is set; boolean flag, no value)\n"
	          << "  --tracking-stats    Enable Umbra allocator hot-path statistics recording\n"
	          << "                      (default: off for pure-speed measurements)\n"
	          << "  --profile-ready-file FILE  Pause after setup/warmup and write FILE; resume when FILE.go exists\n"
	          << "  --profile-cpu-stats         Report process user/system CPU time consumed by the query phase\n"
	          << "  --help, -h          Show this help and exit\n"
	          << "\n"
	          << "Workloads:\n"
	          << "  sql     Synthetic analytical queries (aggregation, GROUP BY/ORDER BY, hash join, window\n"
	          << "          functions, string_agg/list, top-k sort) with deterministic result checks.\n"
	          << "  tpch    Attempts 'LOAD tpch' (with extension autoinstall disabled), 'CALL dbgen(sf=SF)'\n"
	          << "          and 'PRAGMA tpch(N)' for the selected query numbers. If the extension is not\n"
	          << "          available, prints tpch_available=0 and skips without failing the mode.\n"
	          << "  ssb / job / clickbench  Loads tables via DIR/<name>/setup.sql into the fresh in-memory\n"
	          << "          database, then runs the selected DIR/<name>/queries/*.sql files (sorted by name).\n"
	          << "          Setup time is reported separately and excluded from query throughput.\n"
	          << "  tpcds   Attempts 'LOAD tpcds', 'CALL dsdgen(sf=SF)' and 'PRAGMA tpcds(N, sf=SF)'.\n"
	          << "          Prints tpcds_available=0 and skips if the extension is unavailable.\n"
	          << "\n"
	          << "Output:\n"
	          << "  Human-readable headers/summaries ('=== MODE <name> ===', 'summary: ...') plus stable\n"
	          << "  key=value lines per mode (mode, enabled, workload, threads, mode_status, elapsed_ms,\n"
	          << "  queries, queries_per_sec, rss_bytes, rss_peak_bytes, logical_used_bytes,\n"
	          << "  logical_max_bytes, arena_*, budget_*, buffer_*, query_region_*).\n"
	          << "  'queries_per_sec' is over the SQL/TPC-H/external query phases (setup excluded).\n"
	          << "  tpch_available is -1 when TPC-H was not requested.\n"
	          << "\n"
	          << "Exit status:\n"
	          << "  0  Harness ran and at least one selected mode completed (skipped TPC-H counts as success).\n"
	          << "     A failed mode prints mode_status=failed and error=... and does not stop other modes.\n"
	          << "  1  Every selected mode failed (workload/database error).\n"
	          << "  2  Invalid arguments.\n"
	          << "\n"
	          << "Examples:\n"
	          << "  " << program << "\n"
	          << "  " << program << " --workload sql --mode baseline,umbra --threads 4 --sql-iterations 3\n"
	          << "  " << program << " --workload tpch --mode umbra --arena-size 1G --tpch-sf 0.1\n"
	          << "  " << program << " --workload tpcds --tpcds-sf 1 --extension-directory /path/to/extensions --allow-unsigned-extensions\n"
	          << "  " << program << " --workload bench --data-dir /tmp/scope1_bench_run --mode baseline,umbra --arena-percent 40\n";
}

//===--------------------------------------------------------------------===//
// RSS helpers
//===--------------------------------------------------------------------===//

struct RssInfo {
	uint64_t current = 0;
	uint64_t peak = 0;
};

RssInfo GetRssInfo() {
	RssInfo info;
#if defined(__APPLE__)
	mach_task_basic_info_data_t basic_info;
	mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
	if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&basic_info), &count) ==
	    KERN_SUCCESS) {
		info.current = static_cast<uint64_t>(basic_info.resident_size);
		info.peak = static_cast<uint64_t>(basic_info.resident_size_max);
	}
	struct rusage usage;
	if (getrusage(RUSAGE_SELF, &usage) == 0) {
		const uint64_t maxrss = static_cast<uint64_t>(usage.ru_maxrss); // bytes on macOS
		if (maxrss > info.peak) {
			info.peak = maxrss;
		}
	}
#elif defined(__linux__)
	FILE *file = std::fopen("/proc/self/statm", "r");
	if (file) {
		unsigned long long total_pages = 0;
		unsigned long long resident_pages = 0;
		if (std::fscanf(file, "%llu %llu", &total_pages, &resident_pages) == 2) {
			const long page_size = sysconf(_SC_PAGESIZE);
			if (page_size > 0) {
				info.current = static_cast<uint64_t>(resident_pages) * static_cast<uint64_t>(page_size);
			}
		}
		std::fclose(file);
	}
	struct rusage usage;
	if (getrusage(RUSAGE_SELF, &usage) == 0) {
		info.peak = static_cast<uint64_t>(usage.ru_maxrss) * 1024ULL; // KiB on Linux
	}
#else
	(void)info;
#endif
	return info;
}

double ElapsedMs(Clock::time_point start, Clock::time_point end) {
	return std::chrono::duration<double, std::milli>(end - start).count();
}

struct CpuTimeMs {
	double user_ms = 0;
	double sys_ms = 0;
	int64_t minor_faults = 0;
	int64_t major_faults = 0;
};

CpuTimeMs GetProcessCpuTimeMs() {
	CpuTimeMs result;
	struct rusage usage;
	if (getrusage(RUSAGE_SELF, &usage) == 0) {
		result.user_ms = static_cast<double>(usage.ru_utime.tv_sec) * 1000.0 +
		                 static_cast<double>(usage.ru_utime.tv_usec) / 1000.0;
		result.sys_ms = static_cast<double>(usage.ru_stime.tv_sec) * 1000.0 +
		                static_cast<double>(usage.ru_stime.tv_usec) / 1000.0;
		result.minor_faults = static_cast<int64_t>(usage.ru_minflt);
		result.major_faults = static_cast<int64_t>(usage.ru_majflt);
	}
	return result;
}

CpuTimeMs CpuTimeDelta(const CpuTimeMs &start, const CpuTimeMs &end) {
	CpuTimeMs result;
	result.user_ms = end.user_ms >= start.user_ms ? end.user_ms - start.user_ms : 0;
	result.sys_ms = end.sys_ms >= start.sys_ms ? end.sys_ms - start.sys_ms : 0;
	result.minor_faults = end.minor_faults >= start.minor_faults ? end.minor_faults - start.minor_faults : 0;
	result.major_faults = end.major_faults >= start.major_faults ? end.major_faults - start.major_faults : 0;
	return result;
}

//===--------------------------------------------------------------------===//
// SQL helpers and synthetic SQL workload
//===--------------------------------------------------------------------===//

void ExecuteStatement(Connection &con, const std::string &sql, const std::string &context) {
	auto result = con.Query(sql);
	if (!result) {
		throw std::runtime_error(context + ": query returned no result");
	}
	if (result->HasError()) {
		throw std::runtime_error(context + ": " + result->GetError());
	}
	try {
		while (auto chunk = result->Fetch()) {
			if (!chunk) {
				break;
			}
		}
	} catch (const std::exception &ex) {
		throw std::runtime_error(context + ": " + ex.what());
	}
	if (result->HasError()) {
		throw std::runtime_error(context + ": " + result->GetError());
	}
}

bool TryExecuteStatement(Connection &con, const std::string &sql, std::string &error) {
	error.clear();
	try {
		auto result = con.Query(sql);
		if (!result) {
			error = "query returned no result";
			return false;
		}
		if (result->HasError()) {
			error = result->GetError();
			return false;
		}
		while (auto chunk = result->Fetch()) {
			if (!chunk) {
				break;
			}
		}
		if (result->HasError()) {
			error = result->GetError();
			return false;
		}
		return true;
	} catch (const std::exception &ex) {
		error = ex.what();
		return false;
	}
}

void RunQueryAll(Connection &con, const std::string &sql, idx_t &row_count, std::vector<Value> &first_row) {
	row_count = 0;
	first_row.clear();
	auto result = con.Query(sql);
	if (!result) {
		throw std::runtime_error("query returned no result: " + sql);
	}
	if (result->HasError()) {
		throw std::runtime_error("query failed: " + result->GetError() + " | " + sql);
	}
	try {
		while (auto chunk = result->Fetch()) {
			if (!chunk || chunk->size() == 0) {
				break;
			}
			if (row_count == 0) {
				first_row.resize(static_cast<size_t>(chunk->ColumnCount()));
				for (idx_t col = 0; col < chunk->ColumnCount(); col++) {
					first_row[static_cast<size_t>(col)] = chunk->GetValue(col, 0);
				}
			}
			row_count += chunk->size();
		}
	} catch (const std::exception &ex) {
		throw std::runtime_error(std::string("query fetch failed: ") + ex.what() + " | " + sql);
	}
	if (result->HasError()) {
		throw std::runtime_error("query failed: " + result->GetError() + " | " + sql);
	}
}

void RequireSql(bool condition, const std::string &message) {
	if (!condition) {
		throw std::runtime_error("sanity check failed: " + message);
	}
}

void RequireSqlInt(const Value &value, int64_t expected, const std::string &label) {
	RequireSql(!value.IsNull(), label + " is NULL");
	int64_t actual = 0;
	try {
		actual = value.GetValue<int64_t>();
	} catch (const std::exception &ex) {
		throw std::runtime_error("sanity check failed: " + label + " conversion: " + ex.what());
	}
	if (actual != expected) {
		throw std::runtime_error("sanity check failed: " + label + " expected " + std::to_string(expected) + " got " +
		                         std::to_string(actual));
	}
}

struct SqlExpectations {
	int64_t sum_v = 0;
	int64_t join_sum = 0;
	int64_t window_sum = 0;
	int64_t string_agg_len = 0;
	int64_t top_sum = 0;
};

uint64_t SqlValue(uint64_t id) {
	return (id * 2654435761ULL) % 1000000ULL;
}

uint64_t SqlWeight(uint64_t id) {
	return (id * 7919ULL) % 100000ULL;
}

SqlExpectations ComputeSqlExpectations() {
	SqlExpectations exp;
	{
		uint64_t sum = 0;
		for (uint64_t id = 0; id < 300000; id++) {
			sum += SqlValue(id);
		}
		exp.sum_v = static_cast<int64_t>(sum);
	}
	{
		uint64_t sum = 0;
		for (uint64_t id = 0; id < 100000; id++) {
			sum += SqlValue(id) * SqlWeight(id);
		}
		exp.join_sum = static_cast<int64_t>(sum);
	}
	{
		uint64_t total = 0;
		for (uint64_t k = 0; k < 100; k++) {
			for (uint64_t j = 0; j < 1200; j++) {
				const uint64_t id = k + 100 * j;
				for (uint64_t d = 0; d <= 10 && d <= j; d++) {
					total += SqlValue(id - 100 * d);
				}
			}
		}
		exp.window_sum = static_cast<int64_t>(total);
	}
	{
		uint64_t total = 0;
		for (uint64_t id = 0; id < 60000; id++) {
			const uint64_t mod = id % 1000;
			const uint64_t digits = mod < 10 ? 1 : (mod < 100 ? 2 : 3);
			total += 4 + digits;
		}
		total += 100ULL * (600ULL - 1ULL); // string_agg separators: 100 groups of 600 rows
		exp.string_agg_len = static_cast<int64_t>(total);
	}
	{
		std::vector<std::pair<uint64_t, uint64_t>> rows;
		rows.reserve(300000);
		for (uint64_t id = 0; id < 300000; id++) {
			rows.emplace_back(SqlValue(id), id);
		}
		std::sort(rows.begin(), rows.end(),
		          [](const std::pair<uint64_t, uint64_t> &a, const std::pair<uint64_t, uint64_t> &b) {
			          if (a.first != b.first) {
				          return a.first > b.first;
			          }
			          return a.second < b.second;
		          });
		uint64_t sum = 0;
		for (size_t i = 0; i < 1000 && i < rows.size(); i++) {
			sum += rows[i].first;
		}
		exp.top_sum = static_cast<int64_t>(sum);
	}
	return exp;
}

const char *const SqlSetupT = "CREATE TABLE t AS SELECT i::BIGINT AS id, (i % 100)::BIGINT AS k, "
                              "((i * CAST(2654435761 AS BIGINT)) % 1000000)::BIGINT AS v, "
                              "'str_' || CAST(i % 1000 AS VARCHAR) AS s FROM range(300000) tbl(i)";

const char *const SqlSetupU = "CREATE TABLE u AS SELECT i::BIGINT AS id, (i % 100)::BIGINT AS k, "
                              "((i * CAST(7919 AS BIGINT)) % 100000)::BIGINT AS w FROM range(100000) tbl(i)";

void RunSqlQuerySet(Connection &con, const SqlExpectations &exp, uint64_t &queries) {
	idx_t rows = 0;
	std::vector<Value> first;

	// Q1: scalar aggregation
	queries++;
	RunQueryAll(con, "SELECT count(*)::BIGINT, CAST(sum(v) AS BIGINT), count(DISTINCT k)::BIGINT FROM t", rows, first);
	RequireSql(rows == 1 && first.size() == 3, "q1 scalar aggregate shape");
	RequireSqlInt(first[0], 300000, "q1 count");
	RequireSqlInt(first[1], exp.sum_v, "q1 sum_v");
	RequireSqlInt(first[2], 100, "q1 distinct k");

	// Q2: GROUP BY + ORDER BY
	queries++;
	RunQueryAll(con,
	            "SELECT k, count(*)::BIGINT AS c, CAST(sum(v) AS BIGINT) AS sv FROM t "
	            "GROUP BY k ORDER BY sv DESC, k LIMIT 10",
	            rows, first);
	RequireSql(rows == 10 && first.size() == 3, "q2 group-by shape");
	RequireSql(!first[0].IsNull() && !first[1].IsNull() && !first[2].IsNull(), "q2 null values");
	RequireSql(first[1].GetValue<int64_t>() > 0, "q2 group count positive");

	// Q3: hash join
	queries++;
	RunQueryAll(con,
	            "SELECT CAST(sum(t.v * u.w) AS BIGINT), count(*)::BIGINT "
	            "FROM t JOIN u ON t.id = u.id AND t.k = u.k",
	            rows, first);
	RequireSql(rows == 1 && first.size() == 2, "q3 join shape");
	RequireSqlInt(first[0], exp.join_sum, "q3 join sum");
	RequireSqlInt(first[1], 100000, "q3 join count");

	// Q4: window function
	queries++;
	RunQueryAll(con,
	            "SELECT count(*)::BIGINT, CAST(sum(r) AS BIGINT) FROM ("
	            "SELECT id, k, sum(v) OVER (PARTITION BY k ORDER BY id ROWS BETWEEN 10 PRECEDING AND CURRENT ROW) AS r "
	            "FROM (SELECT id, k, v FROM t WHERE id < 120000) sq) sq2",
	            rows, first);
	RequireSql(rows == 1 && first.size() == 2, "q4 window shape");
	RequireSqlInt(first[0], 120000, "q4 window count");
	RequireSqlInt(first[1], exp.window_sum, "q4 window sum");

	// Q5: string_agg and list aggregates
	queries++;
	RunQueryAll(con,
	            "SELECT CAST(sum(len(sa)) AS BIGINT), CAST(sum(len(lv)) AS BIGINT) FROM ("
	            "SELECT k, string_agg(s, ',' ORDER BY id) AS sa, list(v) AS lv "
	            "FROM (SELECT id, k, v, s FROM t WHERE id < 60000) sq GROUP BY k) sq2",
	            rows, first);
	RequireSql(rows == 1 && first.size() == 2, "q5 aggregate shape");
	RequireSqlInt(first[0], exp.string_agg_len, "q5 string_agg length sum");
	RequireSqlInt(first[1], 60000, "q5 list length sum");

	// Q6: top-k sort
	queries++;
	RunQueryAll(con,
	            "SELECT CAST(sum(v) AS BIGINT), count(*)::BIGINT FROM ("
	            "SELECT id, k, v FROM t ORDER BY v DESC, id LIMIT 1000) sq",
	            rows, first);
	RequireSql(rows == 1 && first.size() == 2, "q6 top-k shape");
	RequireSqlInt(first[0], exp.top_sum, "q6 top-k sum");
	RequireSqlInt(first[1], 1000, "q6 top-k count");
}

struct SqlOutcome {
	double setup_ms = 0;
	double warmup_ms = 0;
	double query_ms = 0;
	double query_cpu_user_ms = 0;
	double query_cpu_sys_ms = 0;
	int64_t query_minor_faults = 0;
	int64_t query_major_faults = 0;
	double elapsed_ms = 0;
	uint64_t queries = 0;
	bool failed = false;
	std::string error;
};

SqlOutcome RunSqlWorkload(Connection &con, const BenchOptions &opt, const SqlExpectations &exp) {
	SqlOutcome out;
	const auto setup_start = Clock::now();
	try {
		ExecuteStatement(con, SqlSetupT, "sql setup t");
		ExecuteStatement(con, SqlSetupU, "sql setup u");
	} catch (const std::exception &ex) {
		out.setup_ms = ElapsedMs(setup_start, Clock::now());
		out.elapsed_ms = out.setup_ms;
		out.failed = true;
		out.error = ex.what();
		return out;
	}
	out.setup_ms = ElapsedMs(setup_start, Clock::now());
	WaitForProfileGo(opt);
	const auto cpu_start = opt.profile_cpu_stats ? GetProcessCpuTimeMs() : CpuTimeMs {};
	const auto query_start = Clock::now();
	try {
		for (uint64_t iter = 0; iter < opt.sql_iterations; iter++) {
			RunSqlQuerySet(con, exp, out.queries);
		}
	} catch (const std::exception &ex) {
		out.failed = true;
		out.error = ex.what();
	}
	out.query_ms = ElapsedMs(query_start, Clock::now());
	if (opt.profile_cpu_stats) {
		const auto delta = CpuTimeDelta(cpu_start, GetProcessCpuTimeMs());
		out.query_cpu_user_ms = delta.user_ms;
		out.query_cpu_sys_ms = delta.sys_ms;
		out.query_minor_faults = delta.minor_faults;
		out.query_major_faults = delta.major_faults;
	}
	out.elapsed_ms = out.setup_ms + out.query_ms;
	return out;
}

//===--------------------------------------------------------------------===//
// TPC-H workload
//===--------------------------------------------------------------------===//

std::string FormatDouble(double value) {
	std::ostringstream oss;
	oss << std::setprecision(15) << value;
	return oss.str();
}

struct TpchQueryTiming {
	int query = 0;
	double total_ms = 0;
	uint64_t runs = 0;
	idx_t rows = 0;
};

struct TpchOutcome {
	int available = -1;
	double generate_ms = 0;
	double query_ms = 0;
	double query_cpu_user_ms = 0;
	double query_cpu_sys_ms = 0;
	int64_t query_minor_faults = 0;
	int64_t query_major_faults = 0;
	double elapsed_ms = 0;
	uint64_t queries = 0;
	bool failed = false;
	std::string error;
	std::vector<TpchQueryTiming> query_timings;
	std::vector<double> iteration_ms;
};

TpchOutcome RunTpchWorkload(Connection &con, const BenchOptions &opt) {
	TpchOutcome out;
	std::string ignored;
	// Avoid implicit extension downloads when TPC-H is not built or installed.
	TryExecuteStatement(con, "SET autoinstall_known_extensions=false", ignored);
	TryExecuteStatement(con, "SET autoload_known_extensions=false", ignored);

	const auto start = Clock::now();
	std::string load_error;
	if (!TryExecuteStatement(con, "LOAD tpch", load_error)) {
		out.available = 0;
		out.elapsed_ms = ElapsedMs(start, Clock::now());
		return out;
	}
	out.available = 1;
	try {
		ExecuteStatement(con, "CALL dbgen(sf=" + FormatDouble(opt.tpch_sf) + ")", "tpch dbgen");
	} catch (const std::exception &ex) {
		out.generate_ms = ElapsedMs(start, Clock::now());
		out.elapsed_ms = out.generate_ms;
		out.failed = true;
		out.error = ex.what();
		return out;
	}
	out.generate_ms = ElapsedMs(start, Clock::now());

	std::string query_err;
	auto tpch_queries = ResolveQueries(opt.queries, 22, {1, 3, 6, 14}, "TPC-H", query_err);
	if (tpch_queries.empty() && !query_err.empty()) {
		out.failed = true;
		out.error = query_err;
		out.elapsed_ms = out.generate_ms;
		return out;
	}
	for (int query_nr : tpch_queries) {
		TpchQueryTiming timing;
		timing.query = query_nr;
		out.query_timings.push_back(timing);
	}
	WaitForProfileGo(opt);
	const auto cpu_start = opt.profile_cpu_stats ? GetProcessCpuTimeMs() : CpuTimeMs {};
	const auto query_start = Clock::now();
	try {
		for (uint64_t iteration = 0; iteration < opt.tpch_iterations; iteration++) {
			const auto iter_start = Clock::now();
			for (size_t query_idx = 0; query_idx < tpch_queries.size(); query_idx++) {
				const int query_nr = tpch_queries[query_idx];
				idx_t rows = 0;
				std::vector<Value> first;
				const auto single_start = Clock::now();
				out.queries++;
				RunQueryAll(con, "PRAGMA tpch(" + std::to_string(query_nr) + ")", rows, first);
				const double single_ms = ElapsedMs(single_start, Clock::now());
				out.query_timings[query_idx].total_ms += single_ms;
				out.query_timings[query_idx].runs++;
				out.query_timings[query_idx].rows = rows;
			}
			out.iteration_ms.push_back(ElapsedMs(iter_start, Clock::now()));
		}
	} catch (const std::exception &ex) {
		out.failed = true;
		out.error = ex.what();
	}
	out.query_ms = ElapsedMs(query_start, Clock::now());
	if (opt.profile_cpu_stats) {
		const auto delta = CpuTimeDelta(cpu_start, GetProcessCpuTimeMs());
		out.query_cpu_user_ms = delta.user_ms;
		out.query_cpu_sys_ms = delta.sys_ms;
		out.query_minor_faults = delta.minor_faults;
		out.query_major_faults = delta.major_faults;
	}
	out.elapsed_ms = out.generate_ms + out.query_ms;
	return out;
}

//===--------------------------------------------------------------------===//
// External benchmark workloads (SSB, TPC-DS, JOB, ClickBench)
//===--------------------------------------------------------------------===//

std::string ReadTextFile(const std::string &path) {
	std::ifstream input(path, std::ios::binary);
	if (!input) {
		throw std::runtime_error("cannot open file: " + path);
	}
	std::ostringstream buffer;
	buffer << input.rdbuf();
	return buffer.str();
}

std::vector<std::string> SplitSqlStatements(const std::string &text) {
	std::vector<std::string> statements;
	std::string current;
	bool in_single = false;
	bool in_double = false;
	bool in_line_comment = false;
	const size_t n = text.size();
	for (size_t i = 0; i < n; i++) {
		const char c = text[i];
		if (in_line_comment) {
			current += c;
			if (c == '\n') {
				in_line_comment = false;
			}
			continue;
		}
		if (!in_single && !in_double && c == '-' && i + 1 < n && text[i + 1] == '-') {
			in_line_comment = true;
			current += c;
			current += text[++i];
			continue;
		}
		if (c == '\'' && !in_double) {
			current += c;
			if (in_single && i + 1 < n && text[i + 1] == '\'') {
				current += text[++i];
			} else {
				in_single = !in_single;
			}
			continue;
		}
		if (c == '"' && !in_single) {
			current += c;
			if (in_double && i + 1 < n && text[i + 1] == '"') {
				current += text[++i];
			} else {
				in_double = !in_double;
			}
			continue;
		}
		if (c == ';' && !in_single && !in_double) {
			std::string statement = Trim(current);
			if (!statement.empty()) {
				statements.push_back(statement);
			}
			current.clear();
			continue;
		}
		current += c;
	}
	std::string statement = Trim(current);
	if (!statement.empty()) {
		statements.push_back(statement);
	}
	return statements;
}

struct BenchQueryTiming {
	int query = 0;
	double total_ms = 0;
	uint64_t runs = 0;
	idx_t rows = 0;
};

struct BenchOutcome {
	std::string name;
	bool available = true;
	double setup_ms = 0;
	double warmup_ms = 0;
	double query_ms = 0;
	double query_cpu_user_ms = 0;
	double query_cpu_sys_ms = 0;
	int64_t query_minor_faults = 0;
	int64_t query_major_faults = 0;
	double elapsed_ms = 0;
	uint64_t queries = 0;
	bool failed = false;
	std::string error;
	std::vector<BenchQueryTiming> query_timings;
	std::vector<double> iteration_ms;
	bool has_query_stats = false;
	UmbraBufferAllocatorStats stats_before;
	UmbraBufferAllocatorStats stats_after;
};

BenchOutcome RunExternalBenchmark(Connection &con, DatabaseInstance &db, const BenchOptions &opt,
                                  const std::string &name) {
	BenchOutcome out;
	out.name = name;
	const auto setup_start = Clock::now();
	try {
		const std::string base = opt.data_dir + "/" + name;
		const std::string setup_path = base + "/setup.sql";
		if (!std::filesystem::exists(setup_path)) {
			throw std::runtime_error("missing setup file: " + setup_path);
		}
		const auto setup_statements = SplitSqlStatements(ReadTextFile(setup_path));
		for (size_t i = 0; i < setup_statements.size(); i++) {
			ExecuteStatement(con, setup_statements[i], name + " setup statement " + std::to_string(i + 1));
		}

		const std::string queries_dir = base + "/queries";
		if (!std::filesystem::exists(queries_dir)) {
			throw std::runtime_error("missing queries directory: " + queries_dir);
		}
		std::vector<std::string> query_files;
		for (const auto &entry : std::filesystem::directory_iterator(queries_dir)) {
			if (!entry.is_regular_file()) {
				continue;
			}
			if (entry.path().extension() == ".sql") {
				query_files.push_back(entry.path().string());
			}
		}
		std::sort(query_files.begin(), query_files.end());
		if (query_files.empty()) {
			throw std::runtime_error("no .sql query files in " + queries_dir);
		}
		std::vector<std::string> query_texts;
		query_texts.reserve(query_files.size());
		for (const auto &path : query_files) {
			query_texts.push_back(ReadTextFile(path));
		}
		out.setup_ms = ElapsedMs(setup_start, Clock::now());

		std::string query_err;
		const auto selected = ResolveQueries(opt.queries, static_cast<int>(query_texts.size()), {}, name, query_err);
		if (selected.empty() && !query_err.empty()) {
			throw std::runtime_error(query_err);
		}
		for (int query_nr : selected) {
			BenchQueryTiming timing;
			timing.query = query_nr;
			out.query_timings.push_back(timing);
		}
		if (opt.bench_warmup > 0) {
			const auto warmup_start = Clock::now();
			for (uint64_t w = 0; w < opt.bench_warmup; w++) {
				for (int query_nr : selected) {
					idx_t rows = 0;
					std::vector<Value> first;
					RunQueryAll(con, query_texts[static_cast<size_t>(query_nr - 1)], rows, first);
				}
			}
			out.warmup_ms = ElapsedMs(warmup_start, Clock::now());
		}
		WaitForProfileGo(opt);
		const auto cpu_start = opt.profile_cpu_stats ? GetProcessCpuTimeMs() : CpuTimeMs {};
		out.has_query_stats = true;
		out.stats_before = BufferAllocator::Get(db).GetUmbraStats();
		const auto query_start = Clock::now();
		try {
			for (uint64_t iteration = 0; iteration < opt.bench_iterations; iteration++) {
				const auto iter_start = Clock::now();
				for (size_t idx = 0; idx < selected.size(); idx++) {
					const int query_nr = selected[idx];
					idx_t rows = 0;
					std::vector<Value> first;
					const auto single_start = Clock::now();
					out.queries++;
					RunQueryAll(con, query_texts[static_cast<size_t>(query_nr - 1)], rows, first);
					const double single_ms = ElapsedMs(single_start, Clock::now());
					out.query_timings[idx].total_ms += single_ms;
					out.query_timings[idx].runs++;
					out.query_timings[idx].rows = rows;
				}
				out.iteration_ms.push_back(ElapsedMs(iter_start, Clock::now()));
			}
		} catch (const std::exception &ex) {
			out.failed = true;
			out.error = ex.what();
		}
		out.query_ms = ElapsedMs(query_start, Clock::now());
		if (opt.profile_cpu_stats) {
			const auto delta = CpuTimeDelta(cpu_start, GetProcessCpuTimeMs());
			out.query_cpu_user_ms = delta.user_ms;
			out.query_cpu_sys_ms = delta.sys_ms;
			out.query_minor_faults = delta.minor_faults;
			out.query_major_faults = delta.major_faults;
		}
		if (out.has_query_stats) {
			out.stats_after = BufferAllocator::Get(db).GetUmbraStats();
		}
	} catch (const std::exception &ex) {
		out.failed = true;
		out.error = ex.what();
		if (out.setup_ms == 0) {
			out.setup_ms = ElapsedMs(setup_start, Clock::now());
		}
	}
	out.elapsed_ms = out.setup_ms + out.warmup_ms + out.query_ms;
	return out;
}

BenchOutcome RunTpcdsWorkload(Connection &con, DatabaseInstance &db, const BenchOptions &opt) {
	BenchOutcome out;
	out.name = "tpcds";
	std::string ignored;
	TryExecuteStatement(con, "SET autoinstall_known_extensions=false", ignored);
	TryExecuteStatement(con, "SET autoload_known_extensions=false", ignored);

	const auto start = Clock::now();
	std::string load_error;
	if (!TryExecuteStatement(con, "LOAD tpcds", load_error)) {
		out.available = false;
		out.elapsed_ms = ElapsedMs(start, Clock::now());
		return out;
	}
	out.available = true;
	try {
		ExecuteStatement(con, "CALL dsdgen(sf=" + FormatDouble(opt.tpcds_sf) + ")", "tpcds dsdgen");
	} catch (const std::exception &ex) {
		out.setup_ms = ElapsedMs(start, Clock::now());
		out.elapsed_ms = out.setup_ms;
		out.failed = true;
		out.error = ex.what();
		return out;
	}
	out.setup_ms = ElapsedMs(start, Clock::now());

	constexpr int kTpcdsQueryCount = 99;
	std::string query_err;
	const auto selected = ResolveQueries(opt.queries, kTpcdsQueryCount, {}, "TPC-DS", query_err);
	if (selected.empty() && !query_err.empty()) {
		out.failed = true;
		out.error = query_err;
		out.elapsed_ms = out.setup_ms;
		return out;
	}
	for (int query_nr : selected) {
		BenchQueryTiming timing;
		timing.query = query_nr;
		out.query_timings.push_back(timing);
	}
	const std::string sf_text = FormatDouble(opt.tpcds_sf);
	if (opt.bench_warmup > 0) {
		const auto warmup_start = Clock::now();
		for (uint64_t w = 0; w < opt.bench_warmup; w++) {
			for (int query_nr : selected) {
				idx_t rows = 0;
				std::vector<Value> first;
				RunQueryAll(con, "PRAGMA tpcds(" + std::to_string(query_nr) + ", sf=" + sf_text + ")", rows, first);
			}
		}
		out.warmup_ms = ElapsedMs(warmup_start, Clock::now());
	}
	WaitForProfileGo(opt);
	const auto cpu_start = opt.profile_cpu_stats ? GetProcessCpuTimeMs() : CpuTimeMs {};
	out.has_query_stats = true;
	out.stats_before = BufferAllocator::Get(db).GetUmbraStats();
	const auto query_start = Clock::now();
	try {
		for (uint64_t iteration = 0; iteration < opt.bench_iterations; iteration++) {
			const auto iter_start = Clock::now();
			for (size_t idx = 0; idx < selected.size(); idx++) {
				const int query_nr = selected[idx];
				idx_t rows = 0;
				std::vector<Value> first;
				const auto single_start = Clock::now();
				out.queries++;
				RunQueryAll(con, "PRAGMA tpcds(" + std::to_string(query_nr) + ", sf=" + sf_text + ")", rows, first);
				const double single_ms = ElapsedMs(single_start, Clock::now());
				out.query_timings[idx].total_ms += single_ms;
				out.query_timings[idx].runs++;
				out.query_timings[idx].rows = rows;
			}
			out.iteration_ms.push_back(ElapsedMs(iter_start, Clock::now()));
		}
	} catch (const std::exception &ex) {
		out.failed = true;
		out.error = ex.what();
	}
	out.query_ms = ElapsedMs(query_start, Clock::now());
	if (opt.profile_cpu_stats) {
		const auto delta = CpuTimeDelta(cpu_start, GetProcessCpuTimeMs());
		out.query_cpu_user_ms = delta.user_ms;
		out.query_cpu_sys_ms = delta.sys_ms;
		out.query_minor_faults = delta.minor_faults;
		out.query_major_faults = delta.major_faults;
	}
	out.stats_after = BufferAllocator::Get(db).GetUmbraStats();
	out.elapsed_ms = out.setup_ms + out.warmup_ms + out.query_ms;
	return out;
}

//===--------------------------------------------------------------------===//
// Mode execution and output
//===--------------------------------------------------------------------===//

struct ModeResult {
	std::string mode;
	bool enabled = false;
	std::string workload;
	idx_t threads = 1;
	bool failed = false;
	std::string error;

	double elapsed_ms = 0;
	uint64_t queries = 0;
	double queries_per_sec = 0;

	uint64_t rss_bytes = 0;
	uint64_t rss_peak_bytes = 0;
	uint64_t logical_used_bytes = 0;
	uint64_t logical_max_bytes = 0;
	uint64_t used_swap_bytes = 0;

	bool ran_sql = false;
	double sql_elapsed_ms = 0;
	double sql_setup_ms = 0;
	double sql_query_ms = 0;
	double sql_query_cpu_user_ms = 0;
	double sql_query_cpu_sys_ms = 0;
	int64_t sql_query_minor_faults = 0;
	int64_t sql_query_major_faults = 0;
	uint64_t sql_queries = 0;
	double sql_queries_per_sec = 0;

	bool ran_tpch = false;
	int tpch_available = -1;
	double tpch_elapsed_ms = 0;
	double tpch_generate_ms = 0;
	double tpch_query_ms = 0;
	double tpch_query_cpu_user_ms = 0;
	double tpch_query_cpu_sys_ms = 0;
	int64_t tpch_query_minor_faults = 0;
	int64_t tpch_query_major_faults = 0;
	uint64_t tpch_queries = 0;
	double tpch_queries_per_sec = 0;
	std::vector<TpchQueryTiming> tpch_query_timings;
	std::vector<double> tpch_iteration_ms;

	bool ran_ssb = false;
	bool ran_tpcds = false;
	bool ran_job = false;
	bool ran_clickbench = false;
	std::vector<BenchOutcome> bench_outcomes;
	double external_query_ms = 0;

	UmbraBufferAllocatorStats stats;
};

ModeResult RunMode(const std::string &mode_name, const BenchOptions &opt, const SqlExpectations &sql_exp) {
	ModeResult res;
	res.mode = mode_name;
	res.workload = opt.workloads.label;
	res.threads = opt.threads;

	const bool enable_umbra = mode_name == "umbra";

	auto mode_start = Clock::now();
	bool timing_started = false;
	std::string first_error;
	auto record_error = [&first_error](const std::string &message) {
		if (first_error.empty()) {
			first_error = message;
		}
	};

	try {
		SetUmbraBufferAllocatorPageSize(static_cast<idx_t>(opt.umbra_page_size));
		DBConfig config;
		config.options.enable_umbra_buffer_allocator = enable_umbra;
		config.options.umbra_buffer_allocator_memory = static_cast<idx_t>(opt.arena_size);
		config.options.umbra_buffer_allocator_memory_percent = opt.arena_percent;
		config.options.enable_umbra_buffer_allocator_tracking = enable_umbra && opt.tracking_stats;
		if (opt.has_max_memory) {
			config.options.maximum_memory = static_cast<idx_t>(opt.max_memory);
		}
		if (!opt.temp_directory.empty()) {
			config.options.temporary_directory = opt.temp_directory;
			config.options.use_temporary_directory = true;
		}
		if (opt.has_max_temp_size) {
			config.options.maximum_swap_space = static_cast<idx_t>(opt.max_temp_size);
		}
		if (!opt.extension_directory.empty()) {
			config.SetOptionByName("extension_directory", Value(opt.extension_directory));
			if (opt.allow_unsigned_extensions) {
				config.SetOptionByName("allow_unsigned_extensions", Value::BOOLEAN(true));
			}
		}
		DuckDB db(nullptr, &config);
		Connection con(db);
		ExecuteStatement(con, "SET threads = " + std::to_string(static_cast<uint64_t>(opt.threads)), "set threads");

		mode_start = Clock::now();
		timing_started = true;

		if (opt.workloads.sql) {
			res.ran_sql = true;
			auto out = RunSqlWorkload(con, opt, sql_exp);
			res.sql_elapsed_ms = out.elapsed_ms;
			res.sql_setup_ms = out.setup_ms;
			res.sql_query_ms = out.query_ms;
			res.sql_query_cpu_user_ms = out.query_cpu_user_ms;
			res.sql_query_cpu_sys_ms = out.query_cpu_sys_ms;
			res.sql_query_minor_faults = out.query_minor_faults;
			res.sql_query_major_faults = out.query_major_faults;
			res.sql_queries = out.queries;
			if (out.query_ms > 0 && out.queries > 0) {
				res.sql_queries_per_sec = static_cast<double>(out.queries) / (out.query_ms / 1000.0);
			}
			if (out.failed) {
				record_error("sql: " + out.error);
			}
		}
		if (opt.workloads.tpch) {
			res.ran_tpch = true;
			auto out = RunTpchWorkload(con, opt);
			res.tpch_available = out.available;
			res.tpch_elapsed_ms = out.elapsed_ms;
			res.tpch_generate_ms = out.generate_ms;
			res.tpch_query_ms = out.query_ms;
			res.tpch_query_cpu_user_ms = out.query_cpu_user_ms;
			res.tpch_query_cpu_sys_ms = out.query_cpu_sys_ms;
			res.tpch_query_minor_faults = out.query_minor_faults;
			res.tpch_query_major_faults = out.query_major_faults;
			res.tpch_queries = out.queries;
			res.tpch_query_timings = std::move(out.query_timings);
			res.tpch_iteration_ms = std::move(out.iteration_ms);
			if (out.query_ms > 0 && out.queries > 0) {
				res.tpch_queries_per_sec = static_cast<double>(out.queries) / (out.query_ms / 1000.0);
			}
			if (out.failed) {
				record_error("tpch: " + out.error);
			}
		}
		auto run_external = [&](bool selected, bool &ran_flag, const std::string &name) {
			if (!selected) {
				return;
			}
			ran_flag = true;
			auto out = name == "tpcds" ? RunTpcdsWorkload(con, *db.instance, opt)
			                           : RunExternalBenchmark(con, *db.instance, opt, name);
			if (out.failed) {
				record_error(name + ": " + out.error);
			}
			res.external_query_ms += out.query_ms;
			res.bench_outcomes.push_back(std::move(out));
		};
		run_external(opt.workloads.ssb, res.ran_ssb, "ssb");
		run_external(opt.workloads.tpcds, res.ran_tpcds, "tpcds");
		run_external(opt.workloads.job, res.ran_job, "job");
		run_external(opt.workloads.clickbench, res.ran_clickbench, "clickbench");

		// Snapshot stats and logical memory while the database is still alive.
		res.stats = BufferAllocator::Get(*db.instance).GetUmbraStats();
		res.enabled = res.stats.enabled;
		BufferManager &bm = BufferManager::GetBufferManager(*db.instance);
		res.logical_used_bytes = static_cast<uint64_t>(bm.GetUsedMemory());
		res.logical_max_bytes = static_cast<uint64_t>(bm.GetMaxMemory());
		res.used_swap_bytes = static_cast<uint64_t>(bm.GetUsedSwap());
		const auto rss = GetRssInfo();
		res.rss_bytes = rss.current;
		res.rss_peak_bytes = rss.peak;
	} catch (const std::exception &ex) {
		record_error(ex.what());
		if (!timing_started) {
			const auto rss = GetRssInfo();
			res.rss_bytes = rss.current;
			res.rss_peak_bytes = rss.peak;
		}
	}

	const auto mode_end = Clock::now();
	res.elapsed_ms = timing_started ? ElapsedMs(mode_start, mode_end) : 0.0;

	res.queries = res.sql_queries + res.tpch_queries;
	for (const auto &out : res.bench_outcomes) {
		res.queries += out.queries;
	}
	const double query_ms = res.sql_query_ms + res.tpch_query_ms + res.external_query_ms;
	if (query_ms > 0 && res.queries > 0) {
		res.queries_per_sec = static_cast<double>(res.queries) / (query_ms / 1000.0);
	}
	if (!first_error.empty()) {
		res.failed = true;
		res.error = first_error;
	}
	return res;
}

void PrintKey(const char *key, const std::string &value) {
	std::cout << key << "=" << value << "\n";
}

void PrintKeyU64(const char *key, uint64_t value) {
	std::cout << key << "=" << value << "\n";
}

void PrintKeyInt(const char *key, int64_t value) {
	std::cout << key << "=" << value << "\n";
}

void PrintKeyDouble(const char *key, double value) {
	std::cout << key << "=" << std::fixed << std::setprecision(6) << value << std::defaultfloat << "\n";
}

void PrintBenchOutcome(const BenchOutcome &out) {
	const std::string &name = out.name;
	auto key = [&name](const std::string &suffix) { return name + suffix; };
	PrintKeyU64(key("_available").c_str(), out.available ? 1 : 0);
	PrintKeyDouble(key("_setup_ms").c_str(), out.setup_ms);
	PrintKeyDouble(key("_warmup_ms").c_str(), out.warmup_ms);
	PrintKeyDouble(key("_query_elapsed_ms").c_str(), out.query_ms);
	PrintKeyDouble(key("_elapsed_ms").c_str(), out.elapsed_ms);
	PrintKeyU64(key("_queries").c_str(), out.queries);
	const double queries_per_sec = out.query_ms > 0 && out.queries > 0
	                                   ? static_cast<double>(out.queries) / (out.query_ms / 1000.0)
	                                   : 0.0;
	PrintKeyDouble(key("_queries_per_sec").c_str(), queries_per_sec);
	if (out.query_cpu_user_ms > 0 || out.query_cpu_sys_ms > 0) {
		PrintKeyDouble(key("_query_cpu_user_ms").c_str(), out.query_cpu_user_ms);
		PrintKeyDouble(key("_query_cpu_sys_ms").c_str(), out.query_cpu_sys_ms);
		PrintKeyInt(key("_query_minor_faults").c_str(), out.query_minor_faults);
		PrintKeyInt(key("_query_major_faults").c_str(), out.query_major_faults);
	}
	for (size_t idx = 0; idx < out.iteration_ms.size(); idx++) {
		const std::string iter_key = key("_iter_" + std::to_string(idx + 1) + "_ms");
		PrintKeyDouble(iter_key.c_str(), out.iteration_ms[idx]);
	}
	for (const auto &timing : out.query_timings) {
		const std::string suffix = std::to_string(timing.query);
		PrintKeyU64(key("_q" + suffix + "_runs").c_str(), timing.runs);
		PrintKeyU64(key("_q" + suffix + "_rows").c_str(), static_cast<uint64_t>(timing.rows));
		if (timing.runs > 0) {
			PrintKeyDouble(key("_q" + suffix + "_avg_ms").c_str(), timing.total_ms / timing.runs);
		}
	}
	if (!out.has_query_stats) {
		return;
	}
	const auto &a = out.stats_before;
	const auto &b = out.stats_after;
	auto delta = [](uint64_t before, uint64_t after) { return after >= before ? after - before : 0; };
	auto print_delta = [&](const char *suffix, uint64_t before, uint64_t after) {
		const std::string k = key(std::string("_query_") + suffix);
		PrintKeyU64(k.c_str(), delta(before, after));
	};
	print_delta("arena_requests", a.arena_requests, b.arena_requests);
	print_delta("arena_requested_bytes", a.arena_requested_bytes, b.arena_requested_bytes);
	print_delta("arena_failures", a.arena_failures, b.arena_failures);
	print_delta("budget_charged_bytes", a.budget_charged_bytes, b.budget_charged_bytes);
	print_delta("budget_failures", a.budget_failures, b.budget_failures);
	print_delta("reallocations", a.reallocations, b.reallocations);
	print_delta("reallocation_bytes_copied", a.reallocation_bytes_copied, b.reallocation_bytes_copied);
	print_delta("query_regions_created", a.query_regions_created, b.query_regions_created);
	print_delta("query_regions_retired", a.query_regions_retired, b.query_regions_retired);
	print_delta("query_regions_deferred", a.query_regions_deferred, b.query_regions_deferred);
	print_delta("buffer_allocation_requests", a.buffer_allocation_requests, b.buffer_allocation_requests);
	print_delta("buffer_allocation_failures", a.buffer_allocation_failures, b.buffer_allocation_failures);
	print_delta("buffer_requested_bytes", a.buffer_requested_bytes, b.buffer_requested_bytes);
	print_delta("buffer_returned_bytes", a.buffer_returned_bytes, b.buffer_returned_bytes);
	print_delta("buffer_deallocation_requests", a.buffer_deallocation_requests, b.buffer_deallocation_requests);
	print_delta("buffer_deallocated_bytes", a.buffer_deallocated_bytes, b.buffer_deallocated_bytes);
	print_delta("buffer_splits", a.buffer_splits, b.buffer_splits);
	print_delta("buffer_merges", a.buffer_merges, b.buffer_merges);
	print_delta("buffer_lock_contentions", a.buffer_lock_contentions, b.buffer_lock_contentions);
	print_delta("region_allocation_requests", a.region_allocation_requests, b.region_allocation_requests);
	print_delta("region_allocation_failures", a.region_allocation_failures, b.region_allocation_failures);
	print_delta("region_requested_bytes", a.region_requested_bytes, b.region_requested_bytes);
	print_delta("region_returned_bytes", a.region_returned_bytes, b.region_returned_bytes);
	print_delta("region_deallocation_requests", a.region_deallocation_requests, b.region_deallocation_requests);
	print_delta("region_deallocated_bytes", a.region_deallocated_bytes, b.region_deallocated_bytes);
	print_delta("region_small_allocations", a.region_small_allocations, b.region_small_allocations);
	print_delta("region_large_allocations", a.region_large_allocations, b.region_large_allocations);
	print_delta("region_local_free_list_hits", a.region_local_free_list_hits, b.region_local_free_list_hits);
	print_delta("region_local_range_cache_hits", a.region_local_range_cache_hits, b.region_local_range_cache_hits);
	print_delta("region_slow_path_allocations", a.region_slow_path_allocations, b.region_slow_path_allocations);
	print_delta("region_slow_path_deallocations", a.region_slow_path_deallocations, b.region_slow_path_deallocations);
	print_delta("region_refills", a.region_refills, b.region_refills);
	print_delta("region_refill_bytes", a.region_refill_bytes, b.region_refill_bytes);
	print_delta("region_refill_failures", a.region_refill_failures, b.region_refill_failures);
	print_delta("region_upstream_failures", a.region_upstream_failures, b.region_upstream_failures);
	PrintKeyU64(key("_query_region_chunk_bytes_high_water").c_str(), b.region_chunk_bytes_high_water);
	PrintKeyU64(key("_query_arena_high_water_bytes").c_str(), b.arena_high_water_bytes);
	PrintKeyU64(key("_query_buffer_high_water_bytes").c_str(), b.buffer_high_water_bytes);
	PrintKeyU64(key("_query_buffer_current_allocated_bytes").c_str(), b.buffer_current_allocated_bytes);
}

void PrintModeResult(const ModeResult &res) {
	const auto &s = res.stats;

	std::cout << "=== MODE " << res.mode << " ===\n";
	PrintKey("mode", res.mode);
	PrintKeyU64("enabled", res.enabled ? 1 : 0);
	PrintKey("workload", res.workload);
	PrintKeyU64("threads", static_cast<uint64_t>(res.threads));
	PrintKey("mode_status", res.failed ? "failed" : "ok");
	if (res.failed) {
		PrintKey("error", SanitizeOneLine(res.error));
	}
	PrintKeyDouble("elapsed_ms", res.elapsed_ms);
	PrintKeyU64("queries", res.queries);
	PrintKeyDouble("queries_per_sec", res.queries_per_sec);
	PrintKeyU64("rss_bytes", res.rss_bytes);
	PrintKeyU64("rss_peak_bytes", res.rss_peak_bytes);
	PrintKeyU64("logical_used_bytes", res.logical_used_bytes);
	PrintKeyU64("logical_max_bytes", res.logical_max_bytes);
	PrintKeyU64("used_swap_bytes", res.used_swap_bytes);

	// Per-workload breakdown.
	PrintKeyU64("ran_sql", res.ran_sql ? 1 : 0);
	PrintKeyDouble("sql_elapsed_ms", res.sql_elapsed_ms);
	PrintKeyDouble("sql_setup_ms", res.sql_setup_ms);
	PrintKeyDouble("sql_query_elapsed_ms", res.sql_query_ms);
	if (res.sql_query_cpu_user_ms > 0 || res.sql_query_cpu_sys_ms > 0) {
		PrintKeyDouble("sql_query_cpu_user_ms", res.sql_query_cpu_user_ms);
		PrintKeyDouble("sql_query_cpu_sys_ms", res.sql_query_cpu_sys_ms);
		PrintKeyInt("sql_query_minor_faults", res.sql_query_minor_faults);
		PrintKeyInt("sql_query_major_faults", res.sql_query_major_faults);
	}
	PrintKeyU64("sql_queries", res.sql_queries);
	PrintKeyDouble("sql_queries_per_sec", res.sql_queries_per_sec);
	PrintKeyU64("ran_tpch", res.ran_tpch ? 1 : 0);
	PrintKeyInt("tpch_available", res.tpch_available);
	PrintKeyDouble("tpch_elapsed_ms", res.tpch_elapsed_ms);
	PrintKeyDouble("tpch_generate_ms", res.tpch_generate_ms);
	PrintKeyDouble("tpch_query_elapsed_ms", res.tpch_query_ms);
	if (res.tpch_query_cpu_user_ms > 0 || res.tpch_query_cpu_sys_ms > 0) {
		PrintKeyDouble("tpch_query_cpu_user_ms", res.tpch_query_cpu_user_ms);
		PrintKeyDouble("tpch_query_cpu_sys_ms", res.tpch_query_cpu_sys_ms);
		PrintKeyInt("tpch_query_minor_faults", res.tpch_query_minor_faults);
		PrintKeyInt("tpch_query_major_faults", res.tpch_query_major_faults);
	}
	PrintKeyU64("tpch_queries", res.tpch_queries);
	PrintKeyDouble("tpch_queries_per_sec", res.tpch_queries_per_sec);
	for (size_t idx = 0; idx < res.tpch_iteration_ms.size(); idx++) {
		PrintKeyDouble(("tpch_iter_" + std::to_string(idx + 1) + "_ms").c_str(), res.tpch_iteration_ms[idx]);
	}
	for (const auto &timing : res.tpch_query_timings) {
		const std::string suffix = std::to_string(timing.query);
		PrintKeyU64(("tpch_q" + suffix + "_runs").c_str(), timing.runs);
		PrintKeyU64(("tpch_q" + suffix + "_rows").c_str(), static_cast<uint64_t>(timing.rows));
		if (timing.runs > 0) {
			PrintKeyDouble(("tpch_q" + suffix + "_avg_ms").c_str(), timing.total_ms / timing.runs);
		}
	}
	PrintKeyU64("ran_ssb", res.ran_ssb ? 1 : 0);
	PrintKeyU64("ran_tpcds", res.ran_tpcds ? 1 : 0);
	PrintKeyU64("ran_job", res.ran_job ? 1 : 0);
	PrintKeyU64("ran_clickbench", res.ran_clickbench ? 1 : 0);
	for (const auto &out : res.bench_outcomes) {
		PrintBenchOutcome(out);
	}

	// Umbra integration statistics.
	PrintKeyU64("arena_initialized", s.arena_initialized ? 1 : 0);
	PrintKeyU64("configured_arena_memory", static_cast<uint64_t>(s.configured_arena_memory));
	PrintKeyU64("page_size", static_cast<uint64_t>(s.page_size));
	PrintKeyU64("arena_size", s.arena_size);
	PrintKeyU64("arena_used_bytes", s.arena_used_bytes);
	PrintKeyU64("arena_high_water_bytes", s.arena_high_water_bytes);
	PrintKeyU64("budget_charged_bytes", s.budget_charged_bytes);
	PrintKeyU64("budget_failures", s.budget_failures);
	PrintKeyU64("arena_requests", s.arena_requests);
	PrintKeyU64("arena_requested_bytes", s.arena_requested_bytes);
	PrintKeyU64("arena_failures", s.arena_failures);
	PrintKeyU64("reallocations", s.reallocations);
	PrintKeyU64("reallocation_bytes_copied", s.reallocation_bytes_copied);
	PrintKeyU64("query_regions_created", s.query_regions_created);
	PrintKeyU64("query_regions_retired", s.query_regions_retired);
	PrintKeyU64("query_regions_deferred", s.query_regions_deferred);
	PrintKeyU64("buffer_allocation_requests", s.buffer_allocation_requests);
	PrintKeyU64("buffer_allocation_failures", s.buffer_allocation_failures);
	PrintKeyU64("buffer_requested_bytes", s.buffer_requested_bytes);
	PrintKeyU64("buffer_returned_bytes", s.buffer_returned_bytes);
	PrintKeyU64("buffer_deallocation_requests", s.buffer_deallocation_requests);
	PrintKeyU64("buffer_deallocated_bytes", s.buffer_deallocated_bytes);
	PrintKeyU64("buffer_current_allocated_bytes", s.buffer_current_allocated_bytes);
	PrintKeyU64("buffer_high_water_bytes", s.buffer_high_water_bytes);
	PrintKeyU64("buffer_splits", s.buffer_splits);
	PrintKeyU64("buffer_merges", s.buffer_merges);
	PrintKeyU64("buffer_lock_contentions", s.buffer_lock_contentions);
	PrintKeyU64("region_allocation_requests", s.region_allocation_requests);
	PrintKeyU64("region_allocation_failures", s.region_allocation_failures);
	PrintKeyU64("region_small_allocations", s.region_small_allocations);
	PrintKeyU64("region_large_allocations", s.region_large_allocations);
	PrintKeyU64("region_local_free_list_hits", s.region_local_free_list_hits);
	PrintKeyU64("region_local_range_cache_hits", s.region_local_range_cache_hits);
	PrintKeyU64("region_slow_path_allocations", s.region_slow_path_allocations);
	PrintKeyU64("region_refills", s.region_refills);
	PrintKeyU64("region_refill_bytes", s.region_refill_bytes);
	PrintKeyU64("region_refill_failures", s.region_refill_failures);
	PrintKeyU64("region_upstream_failures", s.region_upstream_failures);
	PrintKeyU64("region_chunk_bytes_high_water", s.region_chunk_bytes_high_water);

	std::ostringstream summary;
	summary << std::fixed << std::setprecision(3);
	summary << "summary: " << res.mode << " status=" << (res.failed ? "failed" : "ok")
	        << " elapsed_ms=" << res.elapsed_ms << " queries=" << res.queries
	        << " queries_per_sec=" << res.queries_per_sec
	        << " arena_high_water_bytes=" << s.arena_high_water_bytes << " budget_failures=" << s.budget_failures
	        << " rss_peak_bytes=" << res.rss_peak_bytes;
	if (res.failed) {
		summary << " error=" << SanitizeOneLine(res.error);
	}
	std::cout << summary.str() << "\n";
}

void PrintSummaryResult(const ModeResult &res) {
	const auto &s = res.stats;
	std::ostringstream summary;
	summary << std::fixed << std::setprecision(3);
	summary << "summary: " << res.mode << " status=" << (res.failed ? "failed" : "ok")
	        << " elapsed_ms=" << res.elapsed_ms << " queries=" << res.queries
	        << " queries_per_sec=" << res.queries_per_sec
	        << " arena_high_water_bytes=" << s.arena_high_water_bytes << " budget_failures=" << s.budget_failures
	        << " rss_peak_bytes=" << res.rss_peak_bytes;
	if (res.failed) {
		summary << " error=" << SanitizeOneLine(res.error);
	}
	std::cout << summary.str() << "\n";
}

} // namespace

int main(int argc, char **argv) {
	for (int i = 1; i < argc; i++) {
		const std::string arg = argv[i];
		if (arg == "--help" || arg == "-h") {
			PrintUsage(argv[0]);
			return 0;
		}
	}

	BenchOptions opt;
	std::string err;
	if (!ApplyCli(argc, argv, opt, err)) {
		std::cerr << "error: " << err << "\n";
		return 2;
	}
	if (!ValidateOptions(opt, err)) {
		std::cerr << "error: " << err << "\n";
		return 2;
	}

	std::cout << "=== UMBRA BUFFER ALLOCATOR BENCHMARK ===\n";
	std::cout << "config: modes=" << Join(opt.modes, ",") << " workload=" << opt.workloads.label
	          << " threads=" << static_cast<uint64_t>(opt.threads)
	          << " arena_size=" << (opt.arena_size == 0 ? std::string("auto") : std::to_string(opt.arena_size))
	          << " sql_iterations=" << opt.sql_iterations << " tpch_sf=" << FormatDouble(opt.tpch_sf)
	          << " tpch_iterations=" << opt.tpch_iterations
	          << " queries=" << (opt.queries.specified ? (opt.queries.all ? std::string("all") : JoinQueryList(opt.queries.list)) : std::string("default"))
	          << " tpcds_sf=" << FormatDouble(opt.tpcds_sf)
	          << " bench_iterations=" << opt.bench_iterations << " data_dir=" << opt.data_dir
	          << " max_memory=" << (opt.has_max_memory ? std::to_string(opt.max_memory) : std::string("default"))
	          << " arena_percent=" << FormatDouble(opt.arena_percent)
	          << " temp_dir=" << (opt.temp_directory.empty() ? std::string("none") : opt.temp_directory)
	          << " max_temp_size=" << (opt.has_max_temp_size ? std::to_string(opt.max_temp_size) : std::string("default"))
	          << " extension_directory="
	          << (opt.extension_directory.empty() ? std::string("default") : opt.extension_directory)
	          << " allow_unsigned_extensions=" << (opt.allow_unsigned_extensions ? 1 : 0)
	          << " tracking_stats=" << (opt.tracking_stats ? 1 : 0) << "\n";

	SqlExpectations sql_exp;
	if (opt.workloads.sql) {
		sql_exp = ComputeSqlExpectations();
	}

	std::vector<ModeResult> results;
	bool any_ok = false;
	for (const auto &mode_name : opt.modes) {
		ModeResult res = RunMode(mode_name, opt, sql_exp);
		PrintModeResult(res);
		if (!res.failed) {
			any_ok = true;
		}
		results.push_back(std::move(res));
	}

	std::cout << "=== SUMMARY ===\n";
	for (const auto &res : results) {
		PrintSummaryResult(res);
	}
	if (!any_ok) {
		std::cerr << "error: all selected modes failed\n";
		return 1;
	}
	return 0;
}
