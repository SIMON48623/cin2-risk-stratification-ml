from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.internal_validation import run_internal_oof
from src.logging_utils import get_logger

logger = get_logger(__name__)

def main() -> None:
    _, _, overall_df = run_internal_oof(model_name='elastic_net', feature_set_name='primary')
    overall_df.to_csv(ROOT / 'results/internal_metrics/elastic_net_overall_metrics.csv', index=False, encoding='utf-8-sig')
    logger.info('Finished elastic_net internal OOF training.')

if __name__ == '__main__':
    main()
