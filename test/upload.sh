#!/bin/sh

python -m build --sdist
twine upload --repository pypitest dist/*
