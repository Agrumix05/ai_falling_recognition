"""Configurazione centrale: percorsi, seed, parametri dei modelli e dei protocolli."""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = (PROJECT_DIR.parent / "ml_accelerometers").resolve()  # solo lettura
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"

SEED = 89
N_SPLITS = 10

# "stratified" = StratifiedKFold (baseline dei notebook originali)
# "group"      = StratifiedGroupKFold con subject_id (UniMiB e UniMiBComplete; UniZgFall ricade su "stratified")
CV_MODE = os.environ.get("FD_CV_MODE", "stratified")

# Verifica rapida: 2 fold, pochi record per classe, modelli ridotti. Risultati in results/quick/.
QUICK_TEST = os.environ.get("FD_QUICK_TEST", "0") == "1"
QUICK_N_SPLITS = 2
QUICK_PER_CLASS = 6
QUICK_RF_ESTIMATORS = 10
QUICK_CATBOOST_ITERATIONS = 20

# Se True, riesegue gli esperimenti anche se i risultati esistono gia' in results/
FORCE_RERUN = False

# Parametri dei modelli
RF_N_ESTIMATORS = 100  # i notebook originali usano 10000 solo per features/UniZgFall
CATBOOST_ITERATIONS = None  # None = default CatBoost (1000)
CATBOOST_LOG_EVERY = 100  # stampa ogni N iterazioni; 0 = nessun log
SVM_PARAMS = dict(probability=True)  # resto: default scikit-learn
RF_PARAMS = dict(random_state=SEED)

# CATBOOST_PARAMS = dict(random_seed=SEED, allow_writing_files=False)
CATBOOST_PARAMS = dict(random_seed=SEED, allow_writing_files=False,
                       task_type="GPU", devices="0")


# Lunghezza di padding dei dati grezzi (valori dei notebook originali).
# Se la lunghezza reale massima la supera, viene usata quella reale. None = sempre il massimo reale.
RAW_MAX_LENGTH = {"UniZgFall": 5150, "UniMiB": 3208, "UniMiBComplete": 3208}

UNIMIB_CLASSES = [
    "Walking", "Running", "GoingUpS", "GoingDownS", "Jumping", "SittingDown",
    "StandingUpFS", "LyingDownFS", "StandingUpFL", "FallingForw", "FallingBack",
    "FallingRight", "FallingLeft", "Syncope", "FallingBackSC", "FallingWithPS",
    "HittingObstacle",
]

UNIZGFALL_CLASSES = ["MW", "MR", "MJ", "WD", "WU", "FF", "FS", "FB", "LD", "OT"]

DATASETS = {
    "UniZgFall": dict(
        data_dir=SOURCE_DIR / "UniZgFall",
        labels_file=SOURCE_DIR / "y_UniZgFall.csv",
        class_names=UNIZGFALL_CLASSES,
        subject_regex=None,  # nessun ID soggetto nei nomi dei file
    ),
    "UniMiB": dict(
        data_dir=SOURCE_DIR / "UniMiB_raw",
        labels_file=SOURCE_DIR / "y_UniMiB_SHAR.csv",
        class_names=UNIMIB_CLASSES,
        subject_regex=r"subject_(\d+)_file_(\d+)\.csv$",
    ),
    "UniMiBComplete": dict(
        data_dir=DATA_DIR / "UniMiBComplete" / "recordings_ml",
        labels_file=DATA_DIR / "UniMiBComplete" / "labels_only.csv",
        class_names=UNIMIB_CLASSES,
        subject_regex=r"subject_(\d+)_file_(\d+)\.csv$",
    ),
}

# Classi di caduta per la metrica binaria caduta vs ADL.
# UniMiB e UniMiBComplete: 9-16 (Falling*, Syncope, HittingObstacle).
# UniZgFall usa la mappatura storica del progetto; la semantica delle sigle non è documentata localmente.
# Per abilitarla inserire una lista di codici label, es. [5, 6, 7].
FALL_CLASSES = {
    "UniMiB": list(range(9, 17)),
    "UniMiBComplete": list(range(9, 17)),
    "UniZgFall": [5, 6, 7],
}

# ---------------------------------------------------------------------------
# Modelli aggiuntivi (non usati dagli esperimenti SVM/RF/CatBoost esistenti).
ADVANCED_RESULTS_DIR = RESULTS_DIR / "advanced"

# XGBOOST_PARAMS = {
#     "n_estimators": 300,
#     "max_depth": 6,
#     "learning_rate": 0.05,
#     "subsample": 0.8,
#     "colsample_bytree": 0.8,
#     "objective": "multi:softprob",
#     "eval_metric": "mlogloss",
#     "tree_method": "hist",
#     "random_state": SEED,
#     "n_jobs": 1,
# }


XGBOOST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "multi:softprob",
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "device": "cuda",
    "random_state": SEED,
    "n_jobs": 1,
}
QUICK_XGBOOST_PARAMS = {"n_estimators": 10, "max_depth": 3}

# Rocket needs a fixed temporal dimension. The existing raw files already use
# zero-padding to 5150/3208 samples; no per-example resampling is applied.
MINIROCKET_NUM_KERNELS = 10000
MULTIROCKET_NUM_KERNELS = 6250
QUICK_ROCKET_NUM_KERNELS = 84

TORCH_BATCH_SIZE = 64
TORCH_LEARNING_RATE = 1e-3
TORCH_WEIGHT_DECAY = 1e-4
TORCH_MAX_EPOCHS = 30
TORCH_EARLY_STOPPING_PATIENCE = 5
TORCH_VALIDATION_FRACTION = 0.2
TORCH_CHANNELS = (32, 64, 128)
QUICK_TORCH_BATCH_SIZE = 16
QUICK_TORCH_MAX_EPOCHS = 2
QUICK_TORCH_CHANNELS = (8, 16, 32)