import { useState, type FormEvent } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { useLogin } from "../../shared/api/hooks";

export function LoginPage() {
  const login = useLogin();
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");

  const submit = (e: FormEvent) => {
    e.preventDefault();
    login.mutate({ username, password }, { onSuccess: () => navigate(params.get("next") || "/read") });
  };
  return (
    <div className="page login">
      <header className="page-head"><h1>Sign in</h1><p>Researchers can save studies. Anyone can read a mammogram without signing in.</p></header>
      <form onSubmit={submit} className="login-form">
        <label className="field"><span>User name</span>
          <input autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)} required /></label>
        <label className="field"><span>Password</span>
          <input type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} required /></label>
        {login.isError && <div className="error" role="alert">{(login.error as Error).message}</div>}
        <button className="primary" type="submit" disabled={login.isPending}>{login.isPending ? "Signing in…" : "Sign in"}</button>
      </form>
    </div>
  );
}
