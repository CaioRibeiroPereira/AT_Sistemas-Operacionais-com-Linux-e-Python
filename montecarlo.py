
import argparse
import asyncio
import math
import multiprocessing
import os
import random
import threading
import time
from datetime import datetime
from multiprocessing import Pool, Process, Value


# Núcleo do cálculo Monte Carlo
def monte_carlo_chunk(samples: int) -> int:
    """Executa um bloco de amostras e retorna o número de hits."""
    hits = 0
    for _ in range(samples):
        x = random.uniform(-1, 1)
        y = random.uniform(-1, 1)
        if x * x + y * y <= 1.0:
            hits += 1
    return hits


# Versão serial

def run_serial(total_samples: int) -> tuple[float, float]:
    """Executa Monte Carlo serialmente."""
    start = time.perf_counter()

    hits = monte_carlo_chunk(total_samples)

    elapsed = time.perf_counter() - start
    pi_est = 4.0 * hits / total_samples

    return pi_est, elapsed


# Processo de log contínuo


def logger_process(log_path: str, stop_flag, progress_val, total_tasks: int):
    """Processo separado que escreve log continuamente."""
    pid = os.getpid()

    with open(log_path, "w", buffering=1) as f:
        f.write(f"[{datetime.now().isoformat()}] LOG INICIADO | PID={pid}\n")

        while not stop_flag.value:
            with progress_val.get_lock():
                done = progress_val.value

            pct = (done / total_tasks) * 100 if total_tasks > 0 else 0

            f.write(
                f"[{datetime.now().isoformat()}] "
                f"PID={pid} | "
                f"Progresso: {done}/{total_tasks} "
                f"({pct:.1f}%)\n"
            )

            time.sleep(0.5)

        f.write(f"[{datetime.now().isoformat()}] LOG ENCERRADO | PID={pid}\n")



# Tarefas assíncronas
async def monitor_task(task_id: int):
    """Simula tarefa assíncrona de monitoramento."""
    duration = random.uniform(0.2, 2.0)
    await asyncio.sleep(duration)

    print(
        f"[ASYNC] Task {task_id:02d} finalizada "
        f"após {duration:.2f}s"
    )


async def run_async_monitors(n_tasks: int):
    """Executa várias tarefas assíncronas simultaneamente."""
    tasks = [
        asyncio.create_task(monitor_task(i))
        for i in range(1, n_tasks + 1)
    ]

    await asyncio.gather(*tasks)


def start_async_monitors_in_thread(n_tasks: int):
    """Executa asyncio em thread separada."""
    asyncio.run(run_async_monitors(n_tasks))


# Versão paralela

def run_parallel(
    n_tasks: int,
    chunk_size: int,
    log_path: str,
    n_async_tasks: int = 20
) -> tuple[float, float]:
    """
    Executa Monte Carlo em paralelo usando multiprocessing.Pool.
    Simultaneamente:
    - Processo de log
    - Tarefas asyncio em thread separada
    """

    total_samples = n_tasks * chunk_size

    stop_flag = Value("b", 0)
    progress_val = Value("i", 0)

    # Processo de log
    log_proc = Process(
        target=logger_process,
        args=(log_path, stop_flag, progress_val, n_tasks)
    )
    log_proc.start()

    # Thread para asyncio
    async_thread = threading.Thread(
        target=start_async_monitors_in_thread,
        args=(n_async_tasks,),
        daemon=True
    )
    async_thread.start()

    start = time.perf_counter()
    total_hits = 0

    with Pool() as pool:
        results = pool.imap_unordered(
            monte_carlo_chunk,
            [chunk_size] * n_tasks
        )

        for hits in results:
            total_hits += hits

            with progress_val.get_lock():
                progress_val.value += 1

    elapsed = time.perf_counter() - start

    # Finaliza logger
    stop_flag.value = 1
    log_proc.join()

    # Aguarda asyncio terminar
    async_thread.join()

    pi_est = 4.0 * total_hits / total_samples

    return pi_est, elapsed


# Argumentos CLI


def parse_args():
    parser = argparse.ArgumentParser(
        description="Monte Carlo Pi - Serial vs Paralelo"
    )

    parser.add_argument(
        "--n-tasks",
        type=int,
        default=200,
        help="Número de blocos/tarefas"
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500000,
        help="Quantidade de amostras por bloco"
    )

    parser.add_argument(
        "--log",
        type=str,
        default="simulation.log",
        help="Arquivo de log"
    )

    parser.add_argument(
        "--async-tasks",
        type=int,
        default=20,
        help="Quantidade de tarefas assíncronas"
    )

    return parser.parse_args()


# Main

def main():
    args = parse_args()

    total_samples = args.n_tasks * args.chunk_size

    print("=" * 60)
    print("MONTE CARLO π - SERIAL VS PARALELO")
    print("=" * 60)
    print(f"Total de amostras : {total_samples:,}")
    print(f"Blocos            : {args.n_tasks}")
    print(f"Tamanho do bloco  : {args.chunk_size:,}")
    print(f"Tarefas async     : {args.async_tasks}")
    print(f"CPUs disponíveis  : {multiprocessing.cpu_count()}")
    print("=" * 60)

    # Serial
    print("\n[1/2] Executando versão serial...")
    pi_serial, t_serial = run_serial(total_samples)

    print(f"π estimado : {pi_serial:.6f}")
    print(f"Erro       : {abs(pi_serial - math.pi):.6f}")
    print(f"Tempo      : {t_serial:.3f} s")

    # Paralelo
    print("\n[2/2] Executando versão paralela...")
    pi_parallel, t_parallel = run_parallel(
        n_tasks=args.n_tasks,
        chunk_size=args.chunk_size,
        log_path=args.log,
        n_async_tasks=args.async_tasks
    )

    print(f"π estimado : {pi_parallel:.6f}")
    print(f"Erro       : {abs(pi_parallel - math.pi):.6f}")
    print(f"Tempo      : {t_parallel:.3f} s")

    # Comparação
    speedup = t_serial / t_parallel if t_parallel > 0 else float("inf")

    print("\n" + "=" * 60)
    print("RESUMO")
    print("=" * 60)
    print(f"{'Versão':<12}{'π estimado':<15}{'Tempo(s)':<12}{'Speedup'}")
    print("-" * 60)
    print(f"{'Serial':<12}{pi_serial:<15.6f}{t_serial:<12.3f}{'1.00x'}")
    print(f"{'Paralela':<12}{pi_parallel:<15.6f}{t_parallel:<12.3f}{speedup:.2f}x")
    print("=" * 60)

    print(f"\nValor real de π : {math.pi:.6f}")
    print(f"Log salvo em    : {args.log}")


if __name__ == "__main__":
    main()
