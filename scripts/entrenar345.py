"""Entrenamiento reiniciable por época. Solo train y validation."""

import _path
from camus import entradas, datos, preproceso, rutas
from camus.red import UNet, perdida
import torch, numpy as np, pandas as pd, random, sys, platform, json, hashlib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
EPOCHS = 30
BATCH = 8


def iniciar(dev):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    m = UNet().to(dev)
    return m, torch.optim.Adam(m.parameters(), lr=0.001)


def tensor(d, k, dev):
    t = torch.from_numpy(d[k])[:, None].to(dev, dtype=torch.float32)
    return t / 255 if k == "x" else t


def paso(m, opt, x, y):
    m.train()
    opt.zero_grad(set_to_none=True)
    loss = perdida(m(x), y)
    loss.backward()
    opt.step()
    return loss.detach()


def piloto(dev, out):
    m, opt = iniciar(dev)
    d = entradas.cargar("base", "train")
    x, y = [torch.from_numpy(d[k][:8, None]).float().to(dev) for k in ("x", "y")]
    x /= 255
    for i in range(150):
        loss = paso(m, opt, x, y)
        if (i + 1) % 10:
            continue
        m.eval()
        with torch.no_grad():
            p = m(x).sigmoid()[:, 0].cpu().numpy()
        score = np.mean([preproceso.dice(a >= 0.5, b) for a, b in zip(p, d["y"][:8])])
        print(i + 1, float(loss), score, flush=True)
        if score >= 0.95:
            break
    fig, ax = plt.subplots(2, 4, figsize=(12, 6))
    for j, a in enumerate(ax.flat):
        a.imshow(d["x"][j], cmap="gray")
        a.contour(d["y"][j], [0.5], colors="cyan")
        a.contour(p[j], [0.5], colors="orange")
        a.axis("off")
    fig.suptitle(f"Piloto en 256 px | experto celeste · red naranja | Dice {score:.4f}")
    fig.savefig(out / "piloto.png")
    plt.close(fig)
    if score < 0.90:
        raise RuntimeError("Revisar piloto antes de entrenar")


@torch.inference_mode()
def validar(m, x, y, d, gt):
    m.eval()
    scores = []
    loss = []
    for i in range(0, len(x), BATCH):
        logits = m(x[i : i + BATCH])
        loss.append(float(perdida(logits, y[i : i + BATCH])))
        for j, p in enumerate(logits.sigmoid()[:, 0].cpu().numpy(), i):
            mask = preproceso.restaurar_mascara(p, entradas.transformacion(d, j), 0.5)
            scores.append(preproceso.dice(mask, gt[j]))
    return float(np.mean(scores)), float(np.mean(loss))


def guardar(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def entrenar(c, dev, out):
    m, opt = iniciar(dev)
    tr, va = [entradas.cargar(c, s) for s in ("train", "validation")]
    x, y, v, w = [tensor(d, k, dev) for d in (tr, va) for k in ("x", "y")]
    gt = [datos.leer_png(rutas.mascara("validation", f)) == 1 for f in va["archivo"]]
    hp = dict(
        config=c,
        huella=entradas.huella(c),
        semilla=SEED,
        batch=BATCH,
        lr=0.001,
        epocas=EPOCHS,
        arquitectura="UNet16_TP3",
        optimizador="Adam",
        perdida="0.5 BCE + 0.5 (1-Dice)",
        aumentos=False,
        paquete=hashlib.sha256((rutas.RAIZ / "paquete.txt").read_bytes()).hexdigest(),
    )
    last = out / f"{c}_ultimo.pt"
    hist = []
    best = -1
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if hp != state["hp"]:
            raise ValueError("Cambió el paquete. Usar otra carpeta de corrida.")
        m.load_state_dict(state["modelo"])
        opt.load_state_dict(state["opt"])
        hist = state["hist"]
        best = state["best"]
        pesos = state["pesos"]
        ep = state["ep"]
    for epoch in range(len(hist) + 1, EPOCHS + 1):
        order = torch.randperm(
            len(x), generator=torch.Generator().manual_seed(SEED + epoch)
        ).to(dev)
        losses = [paso(m, opt, x[idx], y[idx]) for idx in order.split(BATCH)]
        dice, lv = validar(m, v, w, va, gt)
        lt = float(torch.stack(losses).mean())
        if not np.isfinite([lt, lv, dice]).all():
            raise RuntimeError("Pérdida no finita")
        hist.append(dict(epoca=epoch, loss_train=lt, loss_val=lv, dice_val=dice))
        if dice > best:
            best = dice
            ep = epoch
            pesos = {k: t.detach().cpu().clone() for k, t in m.state_dict().items()}
        guardar(
            dict(
                modelo=m.state_dict(),
                opt=opt.state_dict(),
                hp=hp,
                hist=hist,
                best=best,
                ep=ep,
                pesos=pesos,
            ),
            last,
        )
        print(c, hist[-1], flush=True)
    guardar(pesos, out / f"{c}.pt")
    meta = dict(
        **hp,
        epoca=ep,
        dice_checkpoint=best,
        python=platform.python_version(),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if dev == "cuda" else "CPU",
        cuda=torch.version.cuda,
    )
    (out / f"{c}.json").write_text(json.dumps(meta, indent=2))
    df = pd.DataFrame(hist)
    df.to_csv(out / f"{c}.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    df.plot(x="epoca", y=["loss_train", "loss_val"], ax=ax[0], title="Pérdida")
    df.plot(x="epoca", y="dice_val", ax=ax[1], title="Dice en grilla original")
    ax[1].axvline(ep, ls="--", color="gray")
    fig.tight_layout()
    fig.savefig(out / f"{c}.png")
    plt.close(fig)


if __name__ == "__main__":
    from pathlib import Path

    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Seleccioná GPU en Colab")
    if sys.argv[1] == "piloto":
        piloto("cuda", out)
    else:
        entrenar(sys.argv[1], "cuda", out)
