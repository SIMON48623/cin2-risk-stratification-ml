from src.reporting import write_text_report

def build_asset_manifest(output_path):
    write_text_report(output_path, ['# Manuscript asset manifest', '- Table 1 -> results/tables/table_1_variable_dictionary.csv'])
