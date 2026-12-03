#! /usr/bin/env sh

if [ $# -eq 0 ]
then
    set -e
	echo "No arguments supplied, running tests"
    uv run pytest tests --cov=rmellipse tests/ src/  --junitxml=tests/report.xml --cov-report html --cov-report term  --doctest-modules
elif [ "$1" = "open" ]
then
    set -e
    # start htmlcov/index.html
    echo "$(pwd)"/htmlcov/index.html
fi
exit 0
