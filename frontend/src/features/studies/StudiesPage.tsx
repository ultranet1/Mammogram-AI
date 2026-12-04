import { Link } from "react-router-dom";
import { pct } from "../../shared/api/client";
import { useDeleteStudy, useMe, useStudies } from "../../shared/api/hooks";

export function StudiesPage() {
  const me = useMe();
  const signedIn = !!me.data?.authenticated;
  const studies = useStudies(signedIn);
  const del = useDeleteStudy();

  if (me.isLoading) return <p className="muted">Loading…</p>;
  if (!signedIn) {
    return (
      <div className="page narrow">
        <header className="page-head"><h1>My studies</h1>
          <p>Saved readings are private to your account. <Link to="/login?next=/studies">Sign in</Link> to see yours.</p></header>
      </div>
    );
  }
  return (
    <div className="page">
      <header className="page-head">
        <h1>My studies</h1>
        <p>Readings you saved, newest first. Each one is deleted automatically on its retention date, or now if you delete it.</p>
      </header>
      {studies.isError && <div className="error" role="alert">{(studies.error as Error).message}</div>}
      {studies.data?.length === 0 && <p className="muted">No saved studies yet. Tick “Save to my studies” when you upload.</p>}
      {!!studies.data?.length && (
        <div className="table-scroll">
          <table className="studies-table">
            <thead><tr><th scope="col">Image</th><th scope="col">Name</th><th scope="col">Class</th><th scope="col" className="num">Malignant score</th><th scope="col">Model</th><th scope="col">Saved</th><th scope="col">Deleted on</th><th scope="col"><span className="sr-only">Actions</span></th></tr></thead>
            <tbody>
              {studies.data.map((s) => (
                <tr key={s.id}>
                  <td><Link to={`/studies/${s.id}`}><img className="thumb" src={s.thumbnail} alt="" width={44} height={44} /></Link></td>
                  <td><Link to={`/studies/${s.id}`}>{s.study_label || "Untitled study"}</Link></td>
                  <td><span className={`study-label ${s.label}`}>{s.label === "malignant" ? "Malignant class" : "Benign class"}</span></td>
                  <td className="num">{pct(s.malignant_score)}</td>
                  <td>{s.model_version.name} v{s.model_version.version}</td>
                  <td>{new Date(s.created_at).toLocaleString()}</td>
                  <td>{new Date(s.retain_until).toLocaleDateString()}</td>
                  <td><button className="link danger" disabled={del.isPending}
                    onClick={() => { if (confirm("Delete this study and its images? This cannot be undone.")) del.mutate(s.id); }}>Delete</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
