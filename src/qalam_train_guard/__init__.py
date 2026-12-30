"""Standard-library-only import boundary for training guard checks.

The training-input binding validator lives in :mod:`qalam_train_guard.binding`.
Importing this package deliberately does not import that module or any
third-party dependency; callers import the validator explicitly.
"""
