SHELL := /bin/bash
.DEFAULT_GOAL := help

PYTHON ?= python
DEVICE ?=
JOBS ?= 1
MAX_CONC ?=
FORCE ?= 0
PREDICT_IN ?=
CORPUS ?=
STAGE ?= postrf
WITH_CUTOUTS ?= 0
RESUME_TRAINING ?= 0
CONCAT ?= 0
CONCAT_GAP_MS ?= 250

DRYRUN ?= 0
KEEP_CHECKPOINTS ?= 1
KEEP_PIPELINE_LOGS ?= 100
KEEP_JOBLOGS ?=
TB_WIPE ?= 1

ifeq ($(strip $(JOBS)),)
  ifneq ($(strip $(MAX_CONC)),)
    JOBS_VALUE := $(MAX_CONC)
  else
    JOBS_VALUE := 1
  endif
else
  JOBS_VALUE := $(JOBS)
endif

ifeq ($(strip $(KEEP_PIPELINE_LOGS)),)
  ifneq ($(strip $(KEEP_JOBLOGS)),)
    KEEP_PIPELINE_LOGS_VALUE := $(KEEP_JOBLOGS)
  else
    KEEP_PIPELINE_LOGS_VALUE := 100
  endif
else
  KEEP_PIPELINE_LOGS_VALUE := $(KEEP_PIPELINE_LOGS)
endif

FORCE_FLAG := $(if $(filter 1,$(FORCE)),--force,)
DEVICE_FLAG := $(if $(strip $(DEVICE)),--device $(DEVICE),)
JOBS_FLAG := --jobs $(JOBS_VALUE)
PREDICT_IN_FLAG := $(if $(strip $(PREDICT_IN)),--predict-in $(PREDICT_IN),)
CORPUS_FLAG := $(if $(strip $(CORPUS)),--corpus $(CORPUS),)
STAGE_FLAG := --stage $(STAGE)
WITH_CUTOUTS_FLAG := $(if $(filter 1,$(WITH_CUTOUTS)),--with-cutouts,)
RESUME_TRAINING_FLAG := $(if $(filter 1,$(RESUME_TRAINING)),--resume-training,)
CONCAT_FLAG := $(if $(filter 1,$(CONCAT)),--concat,)
CONCAT_GAP_FLAG := $(if $(filter 1,$(CONCAT)),--concat-gap-ms $(CONCAT_GAP_MS),)
CONCAT_CUTOUTS_FLAG := $(if $(filter 1,$(CONCAT)),--concat-cutouts --concat-gap-ms $(CONCAT_GAP_MS),)

.PHONY: help doctor env-check env-print data-index data-prepare data-count \
        training-configs training-run train benchmark-configs prediction-run \
        eval-run rf-configs rf-run cutouts metrics pipeline status \
        clean-benchmark training-clean-logs training-clean-pipeline-logs \
        training-clean-joblogs training-clean-summaries training-clean-checkpoints \
        training-clean-cache training-clean-pyc training-clean-empty training-clean-all

define run_pipeline
	REPO_ROOT="$$(pwd)" $(PYTHON) tools/pipeline.py $(1)
endef

help: ## Show available targets
	@grep -E '^[a-zA-Z0-9._-]+:.*?##' Makefile | sort | awk -F':|##' '{printf "  %-28s %s\n", $$1, $$3}'

doctor: ## Run local preflight checks
	@$(call run_pipeline,doctor $(DEVICE_FLAG) $(JOBS_FLAG))

env-check: ## Compatibility alias for doctor
	@$(MAKE) doctor DEVICE="$(DEVICE)" JOBS="$(JOBS_VALUE)"

env-print: ## Show the resolved local pipeline config
	@$(call run_pipeline,config $(DEVICE_FLAG) $(JOBS_FLAG))

data-index: ## Build corpus_index.json for CORPUS or the default training corpus
	@$(call run_pipeline,data-index $(DEVICE_FLAG) $(JOBS_FLAG) $(CORPUS_FLAG) $(FORCE_FLAG))

data-prepare: ## Build dataset_* folders for CORPUS or the default training corpus
	@$(call run_pipeline,data-prepare $(DEVICE_FLAG) $(JOBS_FLAG) $(CORPUS_FLAG) $(FORCE_FLAG))

data-count: ## Print dataset_* counts
	@$(call run_pipeline,data-count $(DEVICE_FLAG) $(JOBS_FLAG))

training-configs: ## Generate local training configs
	@$(call run_pipeline,training-configs $(DEVICE_FLAG) $(JOBS_FLAG))

training-run: ## Run all generated training configs locally
	@$(call run_pipeline,training-run $(DEVICE_FLAG) $(JOBS_FLAG) $(FORCE_FLAG) $(RESUME_TRAINING_FLAG))

train: ## Generate training configs and run them locally
	@$(call run_pipeline,train $(DEVICE_FLAG) $(JOBS_FLAG) $(FORCE_FLAG) $(RESUME_TRAINING_FLAG))

benchmark-configs: ## Generate local prediction and evaluation configs
	@$(call run_pipeline,benchmark-configs $(DEVICE_FLAG) $(JOBS_FLAG) $(PREDICT_IN_FLAG) $(FORCE_FLAG))

prediction-run: ## Run all prediction configs locally
	@$(call run_pipeline,prediction-run $(DEVICE_FLAG) $(JOBS_FLAG) $(FORCE_FLAG))

eval-run: ## Run evaluation and prediction indexing locally
	@$(call run_pipeline,evaluation-run $(DEVICE_FLAG) $(JOBS_FLAG) $(FORCE_FLAG))

rf-configs: ## Generate local RF configs
	@$(call run_pipeline,rf-configs $(DEVICE_FLAG) $(JOBS_FLAG))

rf-run: ## Run all RF configs locally
	@$(call run_pipeline,rf-run $(DEVICE_FLAG) $(JOBS_FLAG) $(FORCE_FLAG))

cutouts: ## Extract cnn or rf cutouts locally (STAGE=cnn|rf|evaluation|postrf, CONCAT=1 for stitched export)
	@$(call run_pipeline,cutouts $(DEVICE_FLAG) $(JOBS_FLAG) $(STAGE_FLAG) $(FORCE_FLAG) $(CONCAT_FLAG) $(CONCAT_GAP_FLAG))

metrics: ## Build aggregate and per-tape metrics
	@$(call run_pipeline,metrics $(DEVICE_FLAG) $(JOBS_FLAG))

pipeline: ## Run the complete local pipeline
	@$(call run_pipeline,all $(DEVICE_FLAG) $(JOBS_FLAG) $(PREDICT_IN_FLAG) $(FORCE_FLAG) $(WITH_CUTOUTS_FLAG) $(CONCAT_CUTOUTS_FLAG) $(RESUME_TRAINING_FLAG))

status: ## Show local pipeline task status
	@$(call run_pipeline,status $(DEVICE_FLAG) $(JOBS_FLAG))

define guard_path
	if [ -z "$(1)" ]; then echo "Refusing to clean an empty path"; exit 1; fi; \
	case "$(1)" in \
		"/"|"$${HOME}"|"$(abspath .)") echo "Refusing to clean protected path: $(1)"; exit 1 ;; \
	esac
endef

define remove_path
	@$(call guard_path,$(1)); \
	if [ "$(DRYRUN)" = "1" ]; then echo rm -rf "$(1)"; else rm -rf "$(1)"; fi
endef

clean-benchmark: ## Remove generated benchmark configs, runs, logs, state, and metrics
	@$(call remove_path,$(abspath BENCHMARK/cfg))
	@$(call remove_path,$(abspath BENCHMARK/runs))
	@$(call remove_path,$(abspath BENCHMARK/pipeline_logs))
	@$(call remove_path,$(abspath BENCHMARK/pipeline_state))
	@if [ "$(DRYRUN)" = "1" ]; then echo rm -f "$(abspath BENCHMARK/metrics.csv)" "$(abspath BENCHMARK/metrics_per_tape.csv)"; else rm -f "$(abspath BENCHMARK/metrics.csv)" "$(abspath BENCHMARK/metrics_per_tape.csv)"; fi

training-clean-logs: ## Remove TRAINING run logs
	@find "$(abspath TRAINING/runs/models)" -type d -name logs -print | while read -r dir; do \
	  if [ "$(DRYRUN)" = "1" ]; then echo rm -rf "$$dir"; else rm -rf "$$dir"; fi; \
	done

training-clean-pipeline-logs: ## Trim TRAINING pipeline logs to KEEP_PIPELINE_LOGS
	@DIR="$(abspath TRAINING/pipeline_logs)"; \
	if [ -d "$$DIR" ]; then \
	  mapfile -t FILES < <(ls -1t "$$DIR"/* 2>/dev/null || true); \
	  i=0; \
	  for f in "$${FILES[@]}"; do \
	    i=$$((i+1)); \
	    if [ $$i -gt $(KEEP_PIPELINE_LOGS_VALUE) ]; then \
	      if [ "$(DRYRUN)" = "1" ]; then echo rm -f "$$f"; else rm -f "$$f"; fi; \
	    fi; \
	  done; \
	fi

training-clean-joblogs: ## Compatibility alias for training-clean-pipeline-logs
	@$(MAKE) training-clean-pipeline-logs DRYRUN="$(DRYRUN)" KEEP_PIPELINE_LOGS="$(KEEP_PIPELINE_LOGS_VALUE)"

training-clean-summaries: ## Remove TensorBoard summaries when TB_WIPE=1
	@if [ "$(TB_WIPE)" != "1" ]; then echo "TB_WIPE=0, skipping"; exit 0; fi
	@find "$(abspath TRAINING/runs/models)" -type d -name summaries -print | while read -r dir; do \
	  if [ "$(DRYRUN)" = "1" ]; then echo rm -rf "$$dir"; else rm -rf "$$dir"; fi; \
	done

training-clean-checkpoints: ## Keep the newest KEEP_CHECKPOINTS checkpoints per run
	@find "$(abspath TRAINING/runs/models)" -type d -name checkpoints -print | while read -r dir; do \
	  mapfile -t FILES < <(ls -1t "$$dir"/* 2>/dev/null || true); \
	  i=0; \
	  for f in "$${FILES[@]}"; do \
	    i=$$((i+1)); \
	    if [ $$i -gt $(KEEP_CHECKPOINTS) ]; then \
	      if [ "$(DRYRUN)" = "1" ]; then echo rm -f "$$f"; else rm -f "$$f"; fi; \
	    fi; \
	  done; \
	done

training-clean-cache: ## Remove cached spectrograms
	@$(call remove_path,$(abspath TRAINING/runs/cache))

training-clean-pyc: ## Remove Python bytecode
	@find "$(abspath .)" -type d -name "__pycache__" -print | while read -r dir; do \
	  if [ "$(DRYRUN)" = "1" ]; then echo rm -rf "$$dir"; else rm -rf "$$dir"; fi; \
	done
	@find "$(abspath .)" -type f -name "*.pyc" -print | while read -r file; do \
	  if [ "$(DRYRUN)" = "1" ]; then echo rm -f "$$file"; else rm -f "$$file"; fi; \
	done

training-clean-empty: ## Remove empty directories under TRAINING/runs
	@find "$(abspath TRAINING/runs)" -type d -empty -print | while read -r dir; do \
	  if [ "$(DRYRUN)" = "1" ]; then echo rmdir "$$dir"; else rmdir "$$dir"; fi; \
	done

training-clean-all: ## Run all training cleanup targets
	@$(MAKE) training-clean-logs DRYRUN="$(DRYRUN)"
	@$(MAKE) training-clean-pipeline-logs DRYRUN="$(DRYRUN)" KEEP_PIPELINE_LOGS="$(KEEP_PIPELINE_LOGS_VALUE)"
	@$(MAKE) training-clean-summaries DRYRUN="$(DRYRUN)" TB_WIPE="$(TB_WIPE)"
	@$(MAKE) training-clean-checkpoints DRYRUN="$(DRYRUN)" KEEP_CHECKPOINTS="$(KEEP_CHECKPOINTS)"
	@$(MAKE) training-clean-cache DRYRUN="$(DRYRUN)"
	@$(MAKE) training-clean-pyc DRYRUN="$(DRYRUN)"
	@$(MAKE) training-clean-empty DRYRUN="$(DRYRUN)"
