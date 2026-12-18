import { ModelPicker } from "../components/ModelPicker";
import { useWizard } from "../store";

/** Step 2: pick the frozen base model (never modified by WeightSmithy). */
export function PickBase() {
  const base = useWizard((s) => s.base);
  const setBase = useWizard((s) => s.setBase);
  return (
    <ModelPicker
      title="Base model"
      description="The original pretrained weights the fine-tune was derived from. WeightSmithy never modifies this file — the recipe is a small overlay applied at load time."
      value={base}
      onPicked={setBase}
    />
  );
}
