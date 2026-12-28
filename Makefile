.PHONY: check ci-docker analysis
check:
	black --check scripts tests
	isort --check-only --profile black scripts tests
	flake8 --max-line-length 88 --extend-ignore E203 scripts tests
	python3 -B -m pytest -q -p no:cacheprovider

ci-docker:
	docker run --rm -v "$(CURDIR):/work:ro" -w /work python:3.13-bookworm \
		sh -ec 'pip install --no-cache-dir -q -r requirements.txt pytest black isort flake8 && make check'

analysis:
	python3 -m scripts.experiment "$(INPUT)"
	python3 -m scripts.report
