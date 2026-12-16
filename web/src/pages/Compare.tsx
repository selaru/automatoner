import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { get } from "../api";
import { Badge, Notice, Page, fmtBytes, fmtNum } from "../ui";

/** Finished jobs side by side: test metrics, size, time and the settings that differ. */
export default function Compare() {
  const [params] = useSearchParams();
  const ids = params.get("jobs") ?? "";
  const [c, setC] = useState<any>(null);
  const [err, setErr] = useState("");
  useEffect(() => { setC(null); setErr(""); if (ids) get(`/api/compare?jobs=${encodeURIComponent(ids)}`).then(setC).catch((e) => setErr(e.message)); }, [ids]);
  if (!ids) return <Page title="Compare runs"><Notice>Tick two or more jobs on the <Link to="/train">Train</Link> page and press Compare.</Notice></Page>;
  const best = (m: string, id: string) => c.jobs.length > 1 && c.best[m] === id;
  const metrics: string[] = c ? [...(c.primary ? [c.primary] : []), ...c.metrics.filter((m: string) => m !== c.primary)] : [];
  return (
    <Page title="Compare runs" sub={c?.primary ? `Ranked by ${c.primary.replace(/_/g, " ")} on the test split. The best value in each column is in bold.` : undefined}>
      {err && <Notice kind="bad">{err}</Notice>}
      {c?.notes.map((n: string) => <Notice key={n} kind="warn">{n}</Notice>)}
      {c && (
        <div className="tablewrap"><table>
          <thead><tr><th>Model</th><th>Status</th>{metrics.map((m) => <th key={m}>{m.replace(/_/g, " ")}{c.lower_is_better.includes(m) ? " ↓" : ""}</th>)}
            <th>Size</th><th>Seconds</th>{c.settings.map((k: string) => <th key={k}>{k.replace(/_/g, " ")}</th>)}</tr></thead>
          <tbody>{c.jobs.map((j: any, i: number) => (
            <tr key={j.id}>
              <td><Link to={`/jobs/${j.id}`}>{j.model_name}</Link>{i === 0 && c.jobs.length > 1 && j.status === "done" && <> <Badge kind="ok">best</Badge></>}
                <div className="small muted">{j.dataset_name}</div></td>
              <td><Badge kind={j.status === "done" ? "ok" : j.status === "error" ? "bad" : "warn"}>{j.status}</Badge></td>
              {metrics.map((m) => <td key={m} style={best(m, j.id) ? { fontWeight: 700 } : undefined}>{j.metrics[m] !== undefined ? fmtNum(j.metrics[m]) : ""}</td>)}
              <td>{fmtBytes(j.size_bytes ?? undefined)}</td><td>{j.seconds ?? ""}</td>
              {c.settings.map((k: string) => <td key={k}>{j.settings[k] !== undefined ? String(j.settings[k]) : ""}</td>)}
            </tr>))}</tbody></table></div>)}
      {c && c.lower_is_better.length > 0 && <p className="small muted">↓ lower is better.</p>}
      <p><Link to="/train">Back to training</Link></p>
    </Page>
  );
}
