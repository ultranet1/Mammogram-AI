import { Link, useNavigate, useParams } from "react-router-dom";
import { useDeleteStudy, useStudy } from "../../shared/api/hooks";
import { Lightbox } from "../reading/Lightbox";
import { ReadingPanel } from "../reading/ReadingPanel";

export function StudyPage() {
  const { id = "" } = useParams();
  const study = useStudy(id);
  const del = useDeleteStudy();
  const navigate = useNavigate();

  if (study.isLoading) return <p className="muted">Loading study…</p>;
  if (study.isError || !study.data) {
    return <div className="page narrow"><div className="error" role="alert">This study does not exist or is not yours.</div><p><Link to="/studies">Back to my studies</Link></p></div>;
  }
  const remove = () => {
    if (confirm("Delete this study and its images? This cannot be undone.")) del.mutate(id, { onSuccess: () => navigate("/studies") });
  };
  return (
    <div className="analyze study-view">
      <aside className="column studies-col">
        <p><Link to="/studies">← My studies</Link></p>
        <h1 className="study-title">{study.data.study_label || "Untitled study"}</h1>
        <p className="hint">Saved {new Date(study.data.created_at).toLocaleString()}</p>
      </aside>
      <section className="column viewer-col"><Lightbox prediction={study.data} pending={null} ready onFile={() => {}} onBrowse={() => {}} /></section>
      <aside className="column reading-col"><ReadingPanel reading={study.data} onDelete={remove} /></aside>
    </div>
  );
}
