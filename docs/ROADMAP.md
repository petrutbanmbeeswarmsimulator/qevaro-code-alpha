# Roadmap

## Alpha pipeline

- Colab-first QLoRA training and adapter persistence
- Romanian/English JSONL schema and validator
- CLI training, inference, and optional merge tools
- Reproducible smoke-test examples

## Dataset and evaluation

- Establish provenance and license registry
- Build reviewed Romanian and English train/eval/test sets
- Add deduplication, PII/secret scanning, and executable code checks
- Benchmark correctness, bilingual instruction following, security, and regressions

## Productization

- Pin a tested training environment and publish model/data cards
- Add checkpoint resume and experiment tracking
- Create guarded inference service with telemetry and abuse controls
- Run red-team, privacy, security, and legal reviews before distribution
- Define release criteria, rollback procedures, and user feedback loops
