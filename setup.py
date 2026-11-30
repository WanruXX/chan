from setuptools import find_packages, setup


setup(
	name="chan-live-trader",
	version="0.1.0",
	description="Live Chan FX-driven Gate.io futures trading runner",
	packages=find_packages(),
	package_dir={"": "jiushu", "chan": "chan", "tests": "tests"},
	py_modules=[
		"hsvcm_config",
		"hsvcm_features",
		"hsvcm_indicators",
		"hsvcm_tensor_utils",
		"hsvcm_trend",
	],
	install_requires=[
		"numpy",
		"requests",
		"torch",
	],
	python_requires=">=3.10",
)
