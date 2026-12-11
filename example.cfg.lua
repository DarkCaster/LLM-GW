-- example config file

-- gateway server options
server = {
	-- listen_v4 can be a single string or a table (array) of strings
	-- Examples:
	--   Single address: listen_v4 = "127.0.0.1:7777"
	--   All IPv4 addresses: listen_v4 = "0.0.0.0:7777"
	--   Two IPv4 addresses: listen_v4 = {"127.0.0.1:7777", "192.168.1.100:7777"}
	--   Disable IPv4: listen_v4 = "none"
	listen_v4 = "127.0.0.1:7777", -- ipv4 address to listen on, "none" to not start server listener

	-- listen_v6 can be a single string or a table (array) of strings
	-- Examples:
	--   Single address: listen_v6 = "[::1]:7777"
	--   All IPv6 addresses: listen_v6 = "[::]:7777"
	--   Two IPv6 addresses: listen_v6 = {"[::1]:7777", "[fe80::1]:7777"}
	--   Disable IPv6: listen_v6 = "none"
	listen_v6 = "none", -- ipv6 address to listen on, "none" to not start server listener

	-- Default timeouts, you may override it per model or per model-variant
	health_check_timeout = 5.00, -- required param, must be > 0
	engine_startup_timeout = 60.0, -- required param, must be > 0
	engine_idle_timeout = 120.0, -- required param, must be > 0

	-- Response token allowance used only for context-size estimation when both
	-- max_tokens and max_completion_tokens are absent or null in the request.
	-- Explicit request limits take priority; using this fallback logs a warning.
	-- Optional, defaults to 4096; must be a positive finite integer.
	-- Inheritance: server -> model -> model variant; each level can override it.
	fallback_max_tokens = 4096,

	-- Fixed token allowance per image for context-size estimation.
	-- Each image_url content item adds this many tokens; images are not downloaded
	-- or inspected. Does not affect embeddings or modify forwarded requests.
	-- Optional, defaults to 2048; must be a positive finite integer.
	-- Inheritance: server -> model -> model variant; each level can override it.
	default_image_tokens = 2048,

	-- Debug, optional, uncomment to enable
	-- dumps_dir = "dumps" -- dump incoming requests and answers and place it to logfiles inside this directory
	-- clear_dumps_on_start = false -- on startup, remove old dump-files from dumps_dir
}

-- NOTE: there are 2 helper functions available to help with tables and arrays (args)
-- r = concat_arrays(a1, a2) - will merge 2 arrays-tables together in a new array "r", appending contents of a2 to a1. will omit all non-indexed elements
-- r = merge_tables(t1, t2) - will merge 2 tables together in a new table "r", elements with same keys from t2 will replace elements from t1, non-indexed elements will be appended

-- model table example, needs to be included to the "models" table at the end
example_model = {
	engine = presets.engines.llamacpp,
	name = "example-model",
	connect = "http://127.0.0.1:8080", -- base url to forward queries incoming to server when using this model
	-- fallback_max_tokens = 8192, -- optional; inherits server.fallback_max_tokens; must be a positive finite integer
	-- Standalone tokenization uses this model-level value before a variant is selected.
	-- Engine-based tokenization uses the running variant's effective value.
	-- default_image_tokens = 4096, -- optional; inherits server.default_image_tokens; must be a positive finite integer
	-- Standalone tokenization uses this model-level per-image allowance.
	-- Engine-based tokenization uses the running variant's effective allowance.
	-- health_check_timeout = 5.00, -- optional param, if missing, it will use server.health_check_timeout, must be > 0
	-- engine_startup_timeout = 60.0, -- optional param, if missing, it will use server.engine_startup_timeout, must be > 0
	-- engine_idle_timeout = 120.0, -- optional param, if missing, it will use server.engine_startup_timeout, must be > 0
	tokenization = { -- manual tokenization, this table is OPTIONAL
		-- used for initial context size requirements estimation when llama-server is not running
		-- this estimation is less precise than tokenize query with the running llama-server because chat-template is not applied to the messages
		binary = "/path/to/the/llama-tokenize/binary",
		-- base_args = { "--log-disable", "--stdin", "--ids" }, -- optional, only enable to override internal args
		extra_args = { "-m", "/path/to/model.gguf/file" }, -- extra arguments needed for llama-tokenize to work, use to pass model name
		extra_tokens_per_message = 8, -- add extra tokens per each message to compensate chat-template overhead
		extra_tokens = 0, -- add this number to the token count result, to compensate embedded system prompt if present
	},
	variants = {
		{
			binary = "/path/to/the/llama-server/binary", -- llama-server binary to launch, mandatory
			-- connect = "http://127.0.0.1:8080", -- optional, if missing will use value from <this model>
			args = {"-np","1","-ngl","999","-cmoe","-c","32000","-ctk","q8_0","-ctv","q8_0","-ub","4096","-b","4096","--mmap","-m", "/path/to/model.gguf/file"},
			context = 32000, -- context size provided by this variant, used to choose what variant to load to process incoming query
			-- fallback_max_tokens = 2048, -- optional; inherits this model's fallback_max_tokens; must be a positive finite integer
			-- default_image_tokens = 1024, -- optional; inherits this model's default_image_tokens; must be a positive finite integer
			-- engine_startup_timeout = 60.0, -- optional param, if missing, it will use <this model>.engine_startup_timeout
			-- health_check_timeout = 5.00, -- optional param, if missing, it will use <this model>.health_check_timeout, must be > 0
			-- engine_idle_timeout = 120.0, -- optional param, if missing, it will use <this model>.engine_startup_timeout, must be > 0
		},
		{
			binary = "/path/to/the/llama-server/binary", -- llama-server binary to launch, mandatory
			connect = "http://127.0.0.1:8080", -- base url to route incoming query from listen_v4/v6
			args = {"-np","1","-ngl","999","-cmoe","-c","64000","-ctk","q8_0","-ctv","q8_0","-ub","2048","-b","4096","--mmap","-m", "/path/to/model.gguf/file"},
			context = 64000, -- context size provided by this variant, used to choose what variant to load to process incoming query
			-- fallback_max_tokens = 8192, -- optional; inherits this model's fallback_max_tokens; must be a positive finite integer
			-- default_image_tokens = 4096, -- optional; inherits this model's default_image_tokens; must be a positive finite integer
		},
	},
}

-- You must compose all your models here in this table
models = { example_model, --[[ example_model2, example_mode3, etc... ]] }

-- ###################################################################################################################
-- real world example below, you need to download corresponding model-files from HF and llama.cpp builds (+ cuda libs)
-- ###################################################################################################################

-- host/port for llama engine to listen to, used to forward request to
llama_host="127.0.0.1"
llama_port=7778
llama_url="http://"..llama_host..":"..llama_port

-- generic args for llama-server
llama_default_args = {
	"--host", tostring(llama_host),
	"--port", tostring(llama_port),
	"--no-warmup",
	"--no-ui", -- web ui is useless in a case when llama can be started/stopped/restarted any time
	"--verbosity", "4",
	"-cram", "0", "-np", "1", -- caching not needed normally, when we only use llama engine for short time
	"--load-mode", "none",
}

-- full path to llama binaries, download from https://github.com/ggml-org/llama.cpp/releases
llama_bin = [[C:\llama.cpp\llama-b12849-cuda-13.5-x64\llama-server.exe]]
llama_tokenize_bin = [[C:\llama.cpp\llama-b12849-cuda-13.5-x64\llama-tokenize.exe]]

-- helper function to construct default params for llama-server,
-- trying to best fit models into VRAM and maximize performance, effective for MoE models
function get_llama_args(gguf, ctx_sz, ub, b, ctk, ctv)
	assert(type(ctx_sz)=="number", "ctx_sz param must be a number")
	assert(type(ub)=="number" or type(ub)=="nil", "ub param must be a number or nil")
	assert(type(b)=="number" or type(b)=="nil", "b param must be a number or nil")
	assert(type(ctk)=="string" or type(ctk)=="nil", "ctk param must be a string or nil")
	assert(type(ctv)=="string" or type(ctv)=="nil", "ctv param must be a string or nil")

	local args = concat_arrays(llama_default_args, {"-c",tostring(ctx_sz),"-fit","on","--fit-ctx",tostring(ctx_sz),"--fit-target","256"})
	if type(ub)=="number" then args = concat_arrays(args,{"-ub",tostring(ub)}) end
	if type(b)=="number" then args = concat_arrays(args,{"-b",tostring(b)}) end
	if type(ctk)=="string" then args = concat_arrays(args,{"-ctk",ctk}) end
	if type(ctv)=="string" then args = concat_arrays(args,{"-ctv",ctv}) end
	if type(gguf)=="string" and gguf~="" then args = concat_arrays(args,{"-m", gguf}) end
	return args
end

-- helper function for creating new model table from current table, but with additional cmdline arguments for model variants
function clone_with_extra_args(source_model, extra_args, target_name)
	target_model = merge_tables(source_model,{})
	target_model.name = target_name
	target_model.variants = {}
	for _,v in ipairs(source_model.variants) do
		target_variant = merge_tables(v, {})
		target_variant.args = concat_arrays(v.args, extra_args)
		table.insert(target_model.variants, target_variant)
	end
	return target_model
end

function concat_args_with_ngram_map(base_args, extra_args)
	local args = concat_arrays(base_args, extra_args)
	return concat_arrays(args, {"--spec-type", "ngram-map-k", "--spec-ngram-map-k-size-n", "8", "--spec-ngram-map-k-size-m", "8", "--spec-ngram-map-k-min-hits", "2"})
end

function concat_args_with_ngram_mod(base_args, extra_args)
	local args = concat_arrays(base_args, extra_args)
	return concat_arrays(args, {"--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-min", "48", "--spec-ngram-mod-n-max", "64"})
end

-- Qwen3-MoE model examples suitable for HW configs with 32G RAM + 8G VRAM, fast SSD is highly recommended
-- 30B models with Q3 quants will leave extra space for other programs, 80B models will fill almost all RAM.

-- https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF
-- https://huggingface.co/unsloth/Qwen3-30B-A3B-Thinking-2507-GGUF
qwen3_30b_instruct_gguf = [[C:\Qwen\Qwen3-30B-A3B-Instruct-2507-UD-Q3_K_XL.gguf]]
qwen3_30b_thinking_gguf = [[C:\Qwen\Qwen3-30B-A3B-Thinking-2507-UD-Q3_K_XL.gguf]]

function get_qwen3moe_instr_args(gguf, ctx_sz, ub, b, ctk, ctv)
	local args = get_llama_args(gguf, ctx_sz, ub, b, ctk, ctv)
	return concat_args_with_ngram_mod(args, {"--jinja", "--reasoning-format", "none", "--temp", "0.7", "--min-p", "0.00", "--top-p", "0.80", "--top-k", "20", "--presence-penalty", "0.1", "--repeat-penalty", "1.05"})
end

-- you may lower RAM usage a bit by lowering 'ub' parameter from 2048 to 512, however this will slow down prompt processing
qwen3_30b_instruct_model = {
	engine = presets.engines.llamacpp,
	name = "qwen3-30b-instruct",
	connect = llama_url,
	tokenization = { binary = llama_tokenize_bin, extra_args = { "-m", qwen3_30b_instruct_gguf }, extra_tokens_per_message = 8, extra_tokens = 0 },
	variants = {
		{ binary = llama_bin, args = get_qwen3moe_instr_args(qwen3_30b_instruct_gguf,20480,2048,2048), context = 20480 },
		{ binary = llama_bin, args = get_qwen3moe_instr_args(qwen3_30b_instruct_gguf,40960,2048,2048), context = 40960 },
		{ binary = llama_bin, args = get_qwen3moe_instr_args(qwen3_30b_instruct_gguf,61440,2048,2048,"q8_0","q8_0"), context = 61440 },
		{ binary = llama_bin, args = get_qwen3moe_instr_args(qwen3_30b_instruct_gguf,81920,1024,2048,"q8_0","q8_0"), context = 81920 },
		{ binary = llama_bin, args = get_qwen3moe_instr_args(qwen3_30b_instruct_gguf,102400,512,2048,"q8_0","q8_0"), context = 102400 },
	},
}

function get_qwen3moe_think_args(gguf, ctx_sz, ub, b, ctk, ctv)
	local args = get_llama_args(gguf, ctx_sz, ub, b, ctk, ctv)
	return concat_args_with_ngram_mod(args, {"--jinja", "--temp", "0.6", "--min-p", "0.00", "--top-p", "0.95", "--top-k", "20", "--presence-penalty", "0.1", "--repeat-penalty", "1.05"})
end

qwen3_30b_thinking_model = {
	engine = presets.engines.llamacpp,
	name = "qwen3-30b-thinking",
	connect = llama_url,
	tokenization = { binary = llama_tokenize_bin, extra_args = { "-m", qwen3_30b_thinking_gguf }, extra_tokens_per_message = 8, extra_tokens = 0 },
	variants = {
		{ binary = llama_bin, args = get_qwen3moe_think_args(qwen3_30b_thinking_gguf,20480,2048,2048), context = 20480 },
		{ binary = llama_bin, args = get_qwen3moe_think_args(qwen3_30b_thinking_gguf,40960,2048,2048), context = 40960 },
		{ binary = llama_bin, args = get_qwen3moe_think_args(qwen3_30b_thinking_gguf,61440,2048,2048,"q8_0","q8_0"), context = 61440 },
		{ binary = llama_bin, args = get_qwen3moe_think_args(qwen3_30b_thinking_gguf,81920,1024,2048,"q8_0","q8_0"), context = 81920 },
		{ binary = llama_bin, args = get_qwen3moe_think_args(qwen3_30b_thinking_gguf,102400,512,2048,"q8_0","q8_0"), context = 102400 },
	},
}

-- https://huggingface.co/mudler/Qwen3-Coder-Next-APEX-GGUF
qwen3_next_coder_gguf = [[C:\Qwen\Qwen3-Coder-Next-APEX-I-Compact.gguf]]

function get_qwen3moe_next_coder_args(gguf, ctx_sz, ub, b, ctk, ctv)
	local args = get_llama_args(gguf, ctx_sz, ub, b, ctk, ctv)
	return concat_arrays(args, {"--load-mode", "mmap", "--temp", "1.0", "--top-p", "0.95", "--top-k", "40", "--min-p", "0.01"})
end

qwen3_next_coder_model = {
	engine = presets.engines.llamacpp,
	engine_startup_timeout = 120,
	name = "qwen3-next-coder",
	connect = llama_url,
	tokenization = { binary = llama_tokenize_bin, extra_args = { "-m", qwen3_next_coder_gguf }, extra_tokens_per_message = 8, extra_tokens = 0 },
	variants = {
		{ binary = llama_bin, args = get_qwen3moe_next_coder_args(qwen3_next_coder_gguf, 40960,1024,2048), context = 40960 },
		{ binary = llama_bin, args = get_qwen3moe_next_coder_args(qwen3_next_coder_gguf, 81920,1024,2048), context = 81920 },
		{ binary = llama_bin, args = get_qwen3moe_next_coder_args(qwen3_next_coder_gguf, 122880,1024,2048), context = 122880 },
	},
}

-- full path to llama binaries, download from https://github.com/unslothai/llama.cpp/releases
llama_unsloth_bin = [[C:\llama.cpp\llama-unsloth-b13069-mix-eb52623-windows-x64-cuda13-newer\llama-server.exe]]
llama_unsloth_tokenize_bin = [[C:\llama.cpp\llama-unsloth-b13069-mix-eb52623-windows-x64-cuda13-newer\llama-tokenize.exe]]

function get_moe_args(gguf, mmproj, moe_cache, moe_share, ctx_sz, ub, b, mmap, ctk, ctv)
	local args = get_llama_args(gguf, ctx_sz, ub, b, ctk, ctv)

	-- mmap
	if type(mmap)=="boolean" and mmap==true then
		args = concat_arrays(args,{"--load-mode", "mmap"})
	else
		args = concat_arrays(args,{"--load-mode", "none"})
	end

	-- moe cache
	if type(moe_cache)=="number" and moe_cache > 0 then
		args = concat_arrays(args,{"-cmoe", "--moe-cache-mib", tostring(moe_cache)})
	elseif type(moe_cache)=="number" and  moe_cache < 0 then
		args = concat_arrays(args,{"-ncmoe", tostring(0-moe_cache)})
	elseif type(moe_cache)=="string" and moe_cache~="" then
		args = concat_arrays(args,{"-cmoe", "--moe-cache-mib", moe_cache})
	else
		args = concat_arrays(args,{"-cmoe", "--moe-cache-mib", 0})
	end

	-- moe cache cpu share
	if type(moe_share)=="number" and moe_share > 0 then
		args = concat_arrays(args,{"--moe-cache-cpu-share", tostring(moe_share)})
	end

	-- mmproj
	if type(mmproj)=="string" and mmproj~="" then
		args = concat_arrays(args, {"-mm", mmproj, "--no-mmproj-offload"})
	end

	return args
end


-- https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF
inkling2_gguf = [[C:\Inkling\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf]]
inkling2_mmproj_gguf = [[C:\Inkling\mmproj-Inkling-2-Mini-BF16.gguf]]


function get_inkling_args(gguf, mmproj, moe_cache, moe_share, ctx_sz, ub, b, mmap, ctk, ctv)
	local args = get_moe_args(gguf, mmproj, moe_cache, moe_share, ctx_sz, ub, b, mmap, ctk, ctv)
	return concat_arrays(args, {"--fit-target", "0", "--temp", "1.0", "--top-p", "1.0", "--top-k", "0", "--min-p", "0.0"})
end

inkling2_model = {
	engine = presets.engines.llamacpp,
	name = "inkling2",
	connect = llama_url,
	tokenization = { binary = llama_unsloth_tokenize_bin, extra_args = { "-m", inkling2_gguf }, extra_tokens_per_message = 15, extra_tokens = 0 },
	variants = {
		{ binary = llama_unsloth_bin, args = get_inkling_args(inkling2_gguf, inkling2_mmproj_gguf, 2048, 0.75, 131072, 1792, 1792, false, "q8_0", "q8_0"), context = 131072 },
		{ binary = llama_unsloth_bin, args = get_inkling_args(inkling2_gguf, inkling2_mmproj_gguf,  768, 0.90, 262144, 1024, 1024, false, "q8_0", "q8_0"), context = 262144 },
	},
}

inkling2_model_max     = clone_with_extra_args(inkling2_model, {"--reasoning-effort", "max"}, "inkling2-max")
inkling2_model_high    = clone_with_extra_args(inkling2_model, {"--reasoning-effort", "high"}, "inkling2-high")
inkling2_model_medium  = clone_with_extra_args(inkling2_model, {"--reasoning-effort", "medium"}, "inkling2-medium")
inkling2_model_low     = clone_with_extra_args(inkling2_model, {"--reasoning-effort", "low"}, "inkling2-low")
inkling2_model_minimal = clone_with_extra_args(inkling2_model, {"--reasoning-effort", "minimal"}, "inkling2-minimal")
-- inkling2_model_none    = clone_with_extra_args(inkling2_model, {"--reasoning-effort", "none"}, "inkling2-none") -- not differs much from minimal


-- https://huggingface.co/mudler/Qwen3.6-35B-A3B-APEX-MTP-GGUF
qwen36_35b_compact_gguf = [[C:\Qwen\Qwen3.6-35B-A3B-APEX-MTP-I-Compact.gguf]]
qwen36_35b_mmproj_gguf = [[C:\Qwen\Qwen3.6-35B-A3B-APEX-mmproj.gguf]]

function get_qwen_args(gguf, mmproj, moe_cache, moe_share, ctx_sz, ub, b, mmap, ctk, ctv)
	local args = get_moe_args(gguf, mmproj, moe_cache, moe_share, ctx_sz, ub, b, mmap, ctk, ctv)
	args = concat_arrays(args, {"--spec-type", "draft-mtp", "--spec-draft-n-max", "4"})
	return concat_arrays(args, {"--image-min-tokens", "1024", "--fit-target", "0", "--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.00", "--presence-penalty", "0.0", "--repeat-penalty", "1.0"})
end

qwen36_35b_model = {
	engine = presets.engines.llamacpp,
	name = "qwen3.6-35b",
	connect = llama_url,
	tokenization = { binary = llama_unsloth_tokenize_bin, extra_args = { "-m", qwen36_35b_compact_gguf }, extra_tokens_per_message = 12, extra_tokens = 0 },
	variants = {
		{ binary = llama_unsloth_bin, args = get_qwen_args(qwen36_35b_compact_gguf, qwen36_35b_mmproj_gguf, 1024, 0.95, 131072, 1280, 1280, false), context = 131072 },
		{ binary = llama_unsloth_bin, args = get_qwen_args(qwen36_35b_compact_gguf, qwen36_35b_mmproj_gguf, 0   , 0.98, 262144, 1024, 1024, false, "q8_0", "q8_0"), context = 262144 },
	},
}

qwen36_35b_instruct_model = clone_with_extra_args(qwen36_35b_model, {"--temp", "0.7", "--top-p", "0.80", "--presence-penalty", "1.5", "--reasoning", "off"}, "qwen3.6-35b-instruct")


qwen4_35b_gsq_gguf = [[C:\Qwen\Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf]]
qwen4_35b_ngram_gguf = [[C:\Qwen\Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf]] -- BF16
qwen4_35b_mmproj_gguf = [[C:\Qwen\mmproj-Qwen4-35B-A3B-BF16.gguf]]

qwen4_35b_multilingual_fix_gguf = [[C:\Qwen\Qwen4-35B-A3B-multilingual-fix-v3.1.gguf]]
qwen4_35b_ru_fix_gguf = [[C:\Qwen\Qwen4-35B-A3B-ru-fix.gguf]]

qwen4_35b_multilingual_fix = {"--lora", qwen4_35b_multilingual_fix_gguf}
qwen4_35b_ru_fix = {"--lora", qwen4_35b_ru_fix_gguf}

function get_qwen4_args(gguf, ngram, mmproj, mtp, nmax, moe_cache, moe_share, ctx_sz, ub, b, mmap, ctk, ctv, extra)
	local args = get_moe_args(gguf, mmproj, moe_cache, moe_share, ctx_sz, ub, b, mmap, ctk, ctv)

	if type(ngram)=="string" and ngram~="" then
		args = concat_arrays(args, {"--ple", ngram})
	end

	if type(mtp)=="boolean" and mtp==true then
		args = concat_arrays(args, {"--spec-type", "draft-mtp", "--spec-draft-n-max", tostring(nmax)})
	end

	args=concat_arrays(args, {"--image-min-tokens", "1024", "--image-max-tokens", "4096", "--fit-target", "0", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU"})
	args=concat_arrays(args, {"--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.00", "--presence-penalty", "0.0", "--repeat-penalty", "1.0"})

	if type(extra)=="table" then
		args=concat_arrays(args, extra)
	end

	return args
end

qwen4_35b_model = {
	engine = presets.engines.llamacpp,
	name = "qwen4-35b",
	connect = llama_url,
	tokenization = { binary = llama_unsloth_tokenize_bin, extra_args = { "-m", qwen4_35b_gsq_gguf }, extra_tokens_per_message = 25, extra_tokens = 0 },
	variants = {
		{ binary = llama_unsloth_bin, args = get_qwen4_args(qwen4_35b_gsq_gguf, "", qwen4_35b_mmproj_gguf, true, 2, 0, 0.90, 131072, 1536, 1536, true, "q8_0", "q8_0", qwen4_35b_ru_fix), context = 131072 },
		{ binary = llama_unsloth_bin, args = get_qwen4_args(qwen4_35b_gsq_gguf, "", qwen4_35b_mmproj_gguf, false, 2, 0, 0.95, 262144, 768, 768, true, "q8_0", "q8_0", qwen4_35b_ru_fix), context = 262144 },
	},
}

qwen4_35b_model_xhigh = clone_with_extra_args(qwen4_35b_model, {"--reasoning-effort", "xhigh"}, "qwen4-35b-xhigh")
qwen4_35b_model_high = clone_with_extra_args(qwen4_35b_model, {"--reasoning-effort", "high"}, "qwen4-35b-high")
qwen4_35b_model_low = clone_with_extra_args(qwen4_35b_model, {"--reasoning-effort", "low"}, "qwen4-35b-low")
qwen4_35b_model_instruct = clone_with_extra_args(qwen4_35b_model, {"--reasoning", "off", "--temp", "0.7", "--top-p", "0.80", "--top-k", "20", "--min-p", "0.00", "--presence-penalty", "1.5"}, "qwen4-35b-instruct")

-- https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF
-- https://huggingface.co/unsloth/LFM2.5-8B-A1B-GGUF
lfm25_8B_gguf = [[C:\Liquid\LFM2.5-8B-A1B-UD-IQ4_XS.gguf]]

function get_lfm25_8B_args(gguf, ctx_sz, ub, b, ctk, ctv)
	local args = get_llama_args(gguf, ctx_sz, ub, b, ctk, ctv)
	return concat_arrays(args, {"--fit-target", "0", "--temp", "0.1", "--top-k", "80", "--repeat-penalty", "1.05"})
end

lfm25_8B_model = {
	engine = presets.engines.llamacpp,
	name = "LFM2.5-8B",
	connect = llama_url,
	tokenization = { binary = llama_tokenize_bin, extra_args = { "-m", lfm25_8B_gguf }, extra_tokens_per_message = 12, extra_tokens = 0 },
	variants = {
		{ binary = llama_bin, args = get_lfm25_8B_args(lfm25_8B_gguf,65536,2048,2048), context = 65536 },
		{ binary = llama_bin, args = get_lfm25_8B_args(lfm25_8B_gguf,128000,1024,2048), context = 128000 },
	},
}

-- https://huggingface.co/bartowski/mistralai_Ministral-3-3B-Instruct-2512-GGUF
ministral_3_3b_instruct_gguf = [[C:\Mistral\mistralai_Ministral-3-3B-Instruct-2512-Q4_K_L.gguf]]

function get_ministral_3_instr_args(gguf, ctx_sz, ub, b, ctk, ctv)
	local args = get_llama_args(gguf, ctx_sz, ub, b, ctk, ctv)
	return concat_arrays(args, {"--jinja", "--temp", "0.1", "--top-k", "20"})
end

ministral_3_3b_instruct_model = {
	engine = presets.engines.llamacpp,
	name = "ministral-3-3b-instruct",
	connect = llama_url,
	tokenization = { binary = llama_tokenize_bin, extra_args = { "-m", ministral_3_3b_instruct_gguf }, extra_tokens_per_message = 8, extra_tokens = 550 },
	variants = {
		{ binary = llama_bin, args = get_ministral_3_instr_args(ministral_3_3b_instruct_gguf,20480,2048,2048), context = 20480 },
		{ binary = llama_bin, args = get_ministral_3_instr_args(ministral_3_3b_instruct_gguf,40960,1024,2048), context = 40960 },
		{ binary = llama_bin, args = get_ministral_3_instr_args(ministral_3_3b_instruct_gguf,61440,1024,2048,"q8_0","q8_0"), context = 61440 },
		{ binary = llama_bin, args = get_ministral_3_instr_args(ministral_3_3b_instruct_gguf,81920,512,2048,"q8_0","q8_0"), context = 81920 },
		{ binary = llama_bin, args = get_ministral_3_instr_args(ministral_3_3b_instruct_gguf,102400,512,2048,"q8_0","q8_0"), context = 102400 },
		{ binary = llama_bin, args = get_ministral_3_instr_args(ministral_3_3b_instruct_gguf,122880,512,2048,"q8_0","q8_0"), context = 122880 },
	},
}

-- define llama config for secondary models for processing small aux tasks.
-- intended to be run on CPU/RAM without unloading primary models if they are already loaded

llama_aux_port=7779
llama_aux_url="http://"..llama_host..":"..llama_aux_port

-- generic args for aux llama-server
llama_aux_args = {
	"--host", tostring(llama_host),
	"--port", tostring(llama_aux_port),
	"--no-warmup",
	"--verbosity", "2",
	"-cram", "0", "-np", "1",
	"--no-ui",
	"--load-mode","mmap",
}

-- full path to llama binaries, download from https://github.com/ggml-org/llama.cpp/releases
llama_aux_bin = [[C:\llama.cpp\llama-b11397-cpu-x64\llama-server.exe]]
llama_aux_tokenize_bin = [[C:\llama.cpp\llama-b11397-cpu-x64\llama-tokenize.exe]]

-- https://huggingface.co/Casual-Autopsy/snowflake-arctic-embed-l-v2.0-gguf/tree/main
snowflake_arctic_embed_gguf = [[C:\Embedding\snowflake-arctic-embed-l-v2.0-bf16.gguf]]

function get_arctic_args(gguf)
	return concat_arrays(llama_aux_args,{"--embedding", "-c", "8192", "-ub", "4096", "-b", "4096", "-m", gguf})
end

snowflake_arctic_embed_model = {
	engine = presets.engines.llamacpp_secondary,
	engine_idle_timeout = 60.0,
	name = "snowflake-arctic-embed",
	connect = llama_aux_url,
	variants = {
		{ binary = llama_aux_bin, args = get_arctic_args(snowflake_arctic_embed_gguf), context = 8192 },
	},
}

models = {
	qwen3_30b_instruct_model,
	qwen3_30b_thinking_model,
	qwen3_next_coder_model,
	qwen36_35b_model,
	qwen36_35b_instruct_model,
	qwen4_35b_model,
	qwen4_35b_model_xhigh,
	qwen4_35b_model_high,
	qwen4_35b_model_low,
	qwen4_35b_model_instruct,
	inkling2_model,
	inkling2_model_max,
	inkling2_model_high,
	inkling2_model_medium,
	inkling2_model_low,
	inkling2_model_minimal,
	lfm25_8B_model,
	ministral_3_3b_instruct_model,
	snowflake_arctic_embed_model,
}
