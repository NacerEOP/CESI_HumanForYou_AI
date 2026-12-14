"""Séparer explicitement tests autonomes et intégrations historiques/locales."""
import pytest

INTEGRATION={
    'test_collection.py':{'test_raw_integrity','test_zip_is_valid_and_extraction_is_byte_exact','test_csv_readability_dimensions_and_identifiers'},
    'test_audit.py':{'test_dictionary_covers_every_source_column','test_full_frequencies_are_not_truncated','test_badge_pair_accounting_and_closed_dates','test_groups_defined_without_target_and_all_employees_accounted','test_nonzero_rules_have_all_employee_details'},
    'test_cleaning.py':{'test_intermediate_roundtrip_all_columns_and_missing'},
    'test_attendance_features.py':{'test_export_identifiers_quality_and_no_target'},
    'test_merging.py':{'test_development_loader_never_reads_test_and_A_B_share_rows','test_private_assignments_cover_all_rows_without_shared_group'},
    'test_eda.py':{'test_eda_constructor_does_not_read_test_raw_or_consolidated','test_catalog_covers_all_figures_with_five_actual_comments','test_exported_rates_match_counts_and_cannot_overflow_int8','test_notebook_has_real_paragraphs_below_every_figure'},
}

def pytest_collection_modifyitems(items):
    for item in items:
        filename=item.path.name;name=getattr(item,'originalname',item.name)
        if name in INTEGRATION.get(filename,set()):
            item.add_marker(pytest.mark.integration)
            if filename=='test_eda.py' or name=='test_development_loader_never_reads_test_and_A_B_share_rows':
                item.add_marker(pytest.mark.development_only)
            else:item.add_marker(pytest.mark.historical_global)
        elif item.get_closest_marker('integration') is None:item.add_marker(pytest.mark.unit)
