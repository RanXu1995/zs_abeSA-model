"""
Configuration file for ZS_abeSA model training
"""

# Data paths
DATA_PATH = r"D:\课题\正在进行\脾动脉瘤血流动力学课题\第二次做（扩大数据）\图\Figure_8\For_deep_learning.txt"

# Features (5 features)
FEATURES = ['CdSA', 'γSA-pA', 'γSMA-aA', 'CpSA/CSMA', 'TI']
TARGET = 'Aneurysms?'
LOCATION = 'Location'

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.25
N_ESTIMATORS = 50
MAX_DEPTH = 5
MIN_SAMPLES_SPLIT = 10

# Cross-validation
CV_FOLDS = 5
BOOTSTRAP_ITERATIONS = 2000

# Threshold
OPTIMAL_THRESHOLD = 0.5

# Output paths
OUTPUT_DIR = './models/'