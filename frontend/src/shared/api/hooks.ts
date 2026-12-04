import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "./client";

export const useMe = () => useQuery({ queryKey: ["me"], queryFn: api.me, staleTime: 60_000 });
export const useHealth = () => useQuery({ queryKey: ["health"], queryFn: api.health, refetchInterval: 15_000, retry: false });
export const useActiveModel = () => useQuery({ queryKey: ["active-model"], queryFn: api.activeModel, retry: false });
export const useResults = () => useQuery({ queryKey: ["results"], queryFn: api.results, staleTime: Infinity });
export const useStudies = (enabled: boolean) => useQuery({ queryKey: ["studies"], queryFn: api.studies, enabled });
export const useStudy = (id: string) => useQuery({ queryKey: ["study", id], queryFn: () => api.study(id), retry: false });

export function useLogin() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ username, password }: { username: string; password: string }) => api.login(username, password),
    onSuccess: (me) => { qc.setQueryData(["me"], me); qc.invalidateQueries({ queryKey: ["studies"] }); },
  });
}

export function useLogout() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.logout,
    onSuccess: () => { qc.removeQueries({ queryKey: ["studies"] }); qc.invalidateQueries({ queryKey: ["me"] }); },
  });
}

export function useDeleteStudy() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.deleteStudy,
    onSuccess: (_v, id) => { qc.removeQueries({ queryKey: ["study", id] }); qc.invalidateQueries({ queryKey: ["studies"] }); },
  });
}

export function useReadMammogram() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ file, store, label }: { file: File; store: boolean; label?: string }) => api.read(file, store, label),
    onSuccess: (reading) => { if (reading.stored) qc.invalidateQueries({ queryKey: ["studies"] }); },
  });
}
