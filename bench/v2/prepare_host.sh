#!/usr/bin/env bash
# Prepare the Ubuntu Ryzen host for benchmarking (needs sudo). Re-run after every reboot.
#   bash bench/v2/prepare_host.sh
set -uo pipefail

echo "== CPU and SMT topology (check that CPU i and i+16 share a CORE; else edit host.env)"
lscpu | grep -E "Model name|Socket|Core\(s\) per socket|Thread\(s\) per core|CPU\(s\):"
lscpu -e=CPU,CORE | awk 'NR==1 || $1<2 || ($1>=16 && $1<18)'

echo "== Set CPU frequency governor to 'performance'"
if command -v cpupower >/dev/null; then
  sudo cpupower frequency-set -g performance >/dev/null && echo "cpupower: performance"
else
  for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance | sudo tee "$g" >/dev/null; done
fi
for e in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do
  [ -e "$e" ] || continue
  echo performance | sudo tee "$e" >/dev/null 2>&1 || true
done
echo "governors in use: $(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | sort | uniq -c | tr '\n' ' ')"

echo "== Pause automatic package updates during the runs (re-enable afterwards: runbook step H1)"
sudo systemctl stop unattended-upgrades 2>/dev/null || true
sudo systemctl stop apt-daily.timer apt-daily-upgrade.timer 2>/dev/null || true

echo "== Docker data root and the disk behind it (must be the NVMe SSD)"
ROOTDIR="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)"
echo "DockerRootDir: $ROOTDIR"
df -h "$ROOTDIR"
lsblk -d -o NAME,MODEL,TRAN,ROTA,SIZE

echo "== Open-file limit (needs >= 65536 for the load generator)"
echo "soft: $(ulimit -Sn)  hard: $(ulimit -Hn)"
if [ "$(ulimit -Hn)" != "unlimited" ] && [ "$(ulimit -Hn)" -lt 65536 ]; then
  echo "WARNING: raise the hard limit (HTGL_Ryzen_Runbook.docx, step B8) and log in again."
fi

echo "== Background load (should be close to idle)"
uptime
echo "Done. Leave the machine otherwise idle while benchmarks run."
