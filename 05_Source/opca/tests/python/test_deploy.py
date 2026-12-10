"""Invariants of the Docker deployment (deploy/): hardening on every service, which ports are published,
egress-denying networks, read-only mounts, addresses that agree across files, and dashboard/alert
queries that only use metrics the services export. Needs PyYAML (skipped without it); the running
stack is checked by deploy/verify.sh."""
import glob
import json
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tests/python/ -> root
DEPLOY = os.path.join(ROOT, "deploy")

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


def read(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as f:
        return f.read()


def exported_metrics():
    names = set()
    for path in glob.glob(os.path.join(ROOT, "services", "*", "src", "*.cpp")):
        names |= set(re.findall(r'"(opca_[a-z_]+)"', read(path)))
    return names


def used_metrics(expr):
    out = set()
    for m in re.findall(r"\b(opca_[a-z_]+)", expr):
        out.add(re.sub(r"_(bucket|sum|count)$", "", m))
    return out


@unittest.skipUnless(yaml, "PyYAML not installed")
class Compose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = yaml.safe_load(read(DEPLOY, "compose.yaml"))
        cls.svc = cls.c["services"]

    def test_every_service_is_hardened(self):
        for name, s in self.svc.items():
            with self.subTest(name):
                self.assertIs(s.get("read_only"), True)
                self.assertIn("ALL", s.get("cap_drop", []))
                self.assertIn("no-new-privileges:true", s.get("security_opt", []))
                self.assertEqual(s.get("dns"), ["127.0.0.1"])
                self.assertNotIn(str(s.get("user", "0")).split(":")[0], ("0", "root"))
                self.assertFalse(s.get("privileged", False))

    def test_only_the_gateway_and_grafana_publish_ports(self):
        published = {n for n, s in self.svc.items() if s.get("ports")}
        self.assertEqual(published, {"gateway", "grafana"})
        self.assertTrue(all(p.startswith("127.0.0.1:") for p in self.svc["grafana"]["ports"]))

    def test_networks_deny_egress(self):
        nets = self.c["networks"]
        self.assertIs(nets["opca-internal"]["internal"], True)
        self.assertEqual(nets["opca-edge"]["driver_opts"]["com.docker.network.bridge.enable_ip_masquerade"], "false")
        for name in ("inferd", "context", "review", "prometheus"):
            self.assertEqual(set(self.svc[name]["networks"]), {"opca-internal"}, name)
        # The firewall script names the same bridges and subnets.
        fw = read(DEPLOY, "egress-firewall.sh")
        for n in nets.values():
            self.assertIn(n["driver_opts"]["com.docker.network.bridge.name"], fw)
            self.assertIn(n["ipam"]["config"][0]["subnet"], fw)

    def test_weights_keys_mirrors_and_config_are_read_only(self):
        for name, s in self.svc.items():
            for v in s.get("volumes", []):
                src, dst = v.split(":")[0], v.split(":")[1]
                if dst.startswith(("/models", "/etc/opca", "/run/secrets", "/srv/opca", "/etc/prometheus", "/etc/grafana",
                                   "/var/lib/grafana-dashboards")):
                    with self.subTest(service=name, mount=v):
                        self.assertTrue(v.endswith(":ro"))

    def test_addresses_agree_across_files(self):
        ip = {n: s["networks"]["opca-internal"]["ipv4_address"] for n, s in self.svc.items()}
        gw = read(DEPLOY, "config", "gateway.toml")
        for svc, port in (("inferd", 8081), ("context", 8085), ("review", 8090)):
            self.assertIn(f"http://{ip[svc]}:{port}", gw)
        for f in ("context.toml", "review.toml"):
            self.assertIn(f"http://{ip['inferd']}:8081", read(DEPLOY, "config", f))
        prom = yaml.safe_load(read(DEPLOY, "prometheus", "prometheus.yml"))
        targets = {j["job_name"]: j["static_configs"][0]["targets"][0] for j in prom["scrape_configs"]}
        self.assertEqual(targets["gateway"], f"{ip['gateway']}:9464")
        self.assertEqual(targets["inferd"], f"{ip['inferd']}:8081")
        self.assertEqual(targets["context"], f"{ip['context']}:8085")
        self.assertEqual(targets["review"], f"{ip['review']}:8090")
        ds = yaml.safe_load(read(DEPLOY, "grafana", "provisioning", "datasources", "prometheus.yml"))
        self.assertEqual(ds["datasources"][0]["url"], f"http://{ip['prometheus']}:9090")

    def test_grafana_does_not_phone_home(self):
        env = self.svc["grafana"]["environment"]
        for k in ("GF_ANALYTICS_REPORTING_ENABLED", "GF_ANALYTICS_CHECK_FOR_UPDATES", "GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES",
                  "GF_NEWS_NEWS_FEED_ENABLED", "GF_SNAPSHOTS_EXTERNAL_ENABLED"):
            self.assertEqual(env[k], "false", k)
        self.assertEqual(env["GF_SECURITY_DISABLE_GRAVATAR"], "true")


class Monitoring(unittest.TestCase):
    def test_dashboard_and_alerts_use_exported_metrics(self):
        known = exported_metrics()
        self.assertIn("opca_gateway_ttft_seconds", known)
        exprs = []
        dash = json.loads(read(DEPLOY, "grafana", "dashboards", "opca-overview.json"))
        for p in dash["panels"]:
            exprs += [t["expr"] for t in p.get("targets", [])]
        exprs += re.findall(r"expr: (.+)", read(DEPLOY, "prometheus", "alerts.yml"))
        self.assertGreater(len(exprs), 20)
        for e in exprs:
            for m in used_metrics(e):
                self.assertIn(m, known, f"{m} in {e}")


if __name__ == "__main__":
    unittest.main()
