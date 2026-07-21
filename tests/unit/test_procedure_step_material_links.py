from backend.domain.unified_extraction_schemas import DocumentPackage


def test_procedure_step_material_links(
    v3_packages: dict[str, DocumentPackage],
) -> None:
    for package in v3_packages.values():
        materials = {
            material.material_id: material.canonical_name for material in package.materials
        }
        linked_steps = [
            step
            for procedure in package.procedures
            for step in procedure.steps
            if step.material_ids
        ]
        assert linked_steps
        assert all(
            set(step.material_ids) <= set(materials)
            and set(step.material_ids) == set(step.material_roles_in_step)
            for step in linked_steps
        )
