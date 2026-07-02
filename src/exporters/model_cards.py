from src.reporting import write_text_report

def write_model_card(output_path, model_name, feature_set_name, calibration_method, threshold_summary):
    lines = [f'# Model card: {model_name}', '', f'- Feature set: {feature_set_name}', f'- Calibration: {calibration_method}', f'- Threshold summary: {threshold_summary}', '', 'Research use only.']
    write_text_report(output_path, lines)
