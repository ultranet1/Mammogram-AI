import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { pct, type Reading } from "../../shared/api/client";
import { useMe, useReadMammogram } from "../../shared/api/hooks";
import { Lightbox, type Pending } from "./Lightbox";
import { ReadingPanel } from "./ReadingPanel";

const ACCEPT = ".png,.jpg,.jpeg,.tif,.tiff,.bmp,.dcm,.dicom,image/png,image/jpeg,image/tiff,application/dicom";
const BROWSER_PREVIEWABLE = /\.(png|jpe?g|bmp)$/i;

interface SessionItem { key: string; name: string; reading: Reading }

export function ReadPage({ ready }: { ready: boolean }) {
  const me = useMe();
  const read = useReadMammogram();
  const canStore = !!me.data?.is_researcher;
  const [store, setStore] = useState(false);
  const [label, setLabel] = useState("");
  const [items, setItems] = useState<SessionItem[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [pending, setPending] = useState<Pending | null>(null);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const current = items.find((i) => i.key === selected)?.reading ?? null;

  const analyse = useCallback((file: File) => {
    setError(null);
    const previewUrl = BROWSER_PREVIEWABLE.test(file.name) ? URL.createObjectURL(file) : null;
    setPending({ name: file.name, previewUrl });
    const save = canStore && store;
    read.mutate({ file, store: save, label: save ? label.trim() : "" }, {
      onSuccess: (reading) => {
        const key = reading.id ?? `${Date.now()}`;
        setItems((xs) => [{ key, name: reading.study_label || file.name, reading }, ...xs].slice(0, 24));
        setSelected(key);
        setLabel("");
      },
      onError: (e) => setError(`${file.name}: ${(e as Error).message}`),
      onSettled: () => { if (previewUrl) URL.revokeObjectURL(previewUrl); setPending(null); },
    });
  }, [canStore, store, label, read]);

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const file = Array.from(e.clipboardData?.files ?? [])[0];
      if (file && ready && !pending) analyse(file);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [analyse, ready, pending]);

  const openPicker = () => inputRef.current?.click();

  return (
    <div className="analyze">
      <aside className="column studies-col" aria-label="This session">
        <button className="primary" onClick={openPicker} disabled={!ready || !!pending}>Upload a mammogram</button>
        <p className="hint">PNG, JPEG, TIFF (8 or 16-bit) or DICOM. You can also drop a file on the lightbox or paste one.</p>
        {canStore ? (
          <fieldset className="save">
            <label className="check">
              <input type="checkbox" checked={store} onChange={(e) => setStore(e.target.checked)} />
              Save to my studies
            </label>
            {store && (
              <label className="field">
                <span>Name for the study (optional)</span>
                <input value={label} maxLength={120} onChange={(e) => setLabel(e.target.value)} placeholder="e.g. case 12, left CC" />
              </label>
            )}
            {store && <p className="hint">Only the 8-bit images and scores are kept, for 30 days. No file name or DICOM header.</p>}
          </fieldset>
        ) : (
          <p className="hint">{me.data?.authenticated ? "Your account can read but not save studies." : <><Link to="/login">Sign in</Link> as a researcher to save studies.</>}</p>
        )}
        <input ref={inputRef} type="file" accept={ACCEPT} hidden onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) analyse(f);
          e.target.value = "";
        }} />
        {items.length === 0 ? (
          <p className="history-empty">Images you read in this session appear here. Unsaved readings stay in this tab only.</p>
        ) : (
          <ol className="history" aria-label="Session history">
            {items.map((i) => (
              <li key={i.key}>
                <button className={`study ${i.key === selected ? "active" : ""}`} onClick={() => setSelected(i.key)} aria-current={i.key === selected}>
                  <img src={i.reading.images.processed} alt="" width={52} height={52} />
                  <span className="study-text">
                    <span className="study-name" title={i.name}>{i.name}</span>
                    <span className={`study-label ${i.reading.label}`}>
                      {i.reading.label === "malignant" ? "Malignant class" : "Benign class"} · {pct(i.reading.malignant_score, 0)}{i.reading.stored ? " · saved" : ""}
                    </span>
                  </span>
                </button>
              </li>
            ))}
          </ol>
        )}
      </aside>

      <section className="column viewer-col" aria-label="Image viewer">
        <Lightbox prediction={current} pending={pending} ready={ready} onFile={analyse} onBrowse={openPicker} />
        {error && <div className="error" role="alert"><strong>Could not read the image.</strong> {error}</div>}
      </section>

      <aside className="column reading-col" aria-label="Model reading">
        <ReadingPanel reading={current} />
      </aside>
    </div>
  );
}
