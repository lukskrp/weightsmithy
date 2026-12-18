import { CompatPanel } from "../components/CompatPanel";
import { ModelPicker } from "../components/ModelPicker";
import { useWizard } from "../store";

/** Step 3: pick the tuned model; compatibility verdict gates progress. */
export function PickTuned() {
  const base = useWizard((s) => s.base);
  const tuned = useWizard((s) => s.tuned);
  const compat = useWizard((s) => s.compat);
  const setTuned = useWizard((s) => s.setTuned);
  const goTo = useWizard((s) => s.goTo);

  return (
    <div>
      <ModelPicker
        title="Tuned model (fine-tune)"
        description="The fine-tuned weights you downloaded. After extraction and verification you'll be able to delete this large file and keep only the small recipe."
        value={tuned}
        onPicked={setTuned}
      />

      {!base && (
        <div className="banner banner-warn">
          Pick a base model first so compatibility can be checked.{" "}
          <button type="button" className="btn-link" onClick={() => goTo("base")}>
            Go to Base model step
          </button>
        </div>
      )}

      {base && compat && <CompatPanel compat={compat} />}
      {base && tuned && !compat && (
        <p className="status">Checking compatibility…</p>
      )}
    </div>
  );
}
