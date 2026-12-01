package it.unibo.ai.didattica.competition.tablut.experiments;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

import it.unibo.ai.didattica.competition.tablut.aiplayer.Evaluator;
import it.unibo.ai.didattica.competition.tablut.aiplayer.NnueEvaluator;
import it.unibo.ai.didattica.competition.tablut.aiplayer.Negamax;
import it.unibo.ai.didattica.competition.tablut.engine.FastState;
import it.unibo.ai.didattica.competition.tablut.engine.PositionHistory;
import it.unibo.ai.didattica.competition.tablut.training.ExtArena;
import it.unibo.ai.didattica.competition.tablut.training.NnueDataset;

/**
 * Costo e comportamento di quiescenza/estensione su posizioni VERE (di partite di auto-gioco, non casuali dense): per ogni configurazione {@code POTATURA|ESTENSIONI}
 * nodi, secondi, quota di nodi di quiescenza, estensioni, e quanto spesso la mossa coincide con quella della prima configurazione, a profondita' fissa.
 * Uso: {@code ExtSpeed PESI DATASET posizioni profondita' "cfg0;cfg1;..." [ttlog2]}.
 */
public class ExtSpeed {
	public static void main(String[] a) throws Exception {
		final Evaluator ev = NnueEvaluator.fromFile(a[0]);
		final NnueDataset d = NnueDataset.load(a[1]);
		final int n = Integer.parseInt(a[2]), depth = Integer.parseInt(a[3]);
		final int tt = a.length > 5 ? Integer.parseInt(a[5]) : 22;
		final Random rnd = new Random(11);
		final List<FastState> pos = new ArrayList<>();
		final byte[] bb = new byte[81];
		while (pos.size() < n) {
			final int i = rnd.nextInt(Math.min(d.n, 600000));
			if (d.ply(i) < 8 || d.ply(i) > 90 || Math.abs(d.value(i)) > 0.9) {
				continue;
			}
			d.copyBoard(i, bb, 0);
			final FastState f = DataGenSpeed.make(bb, d.role(i) == 1);
			if (f.winner != FastState.WINNER_NONE || !Arrays.equals(f.board, bb)) {
				continue;
			}
			pos.add(f);
		}
		final String[] cfgs = a[4].split(";");
		int[][] moves = new int[cfgs.length][n];
		for (int c = 0; c < cfgs.length; c++) {
			final ExtArena.Cfg cfg = ExtArena.Cfg.parse(cfgs[c]);
			long nodes = 0, qs = 0, ext = 0;
			final long t0 = System.nanoTime();
			for (int i = 0; i < n; i++) {
				final Negamax ng = new Negamax(ev, depth, true, 1 << tt, true, Negamax.ORDER_RECOMMENDED, 1);
				ng.setSafetyMarginMillis(0);
				ng.setPruning(cfg.p);
				ng.setExtensions(cfg.e);
				moves[c][i] = ng.findBestMove(FastState.copyOf(pos.get(i)), 1_000_000_000L, PositionHistory.empty());
				nodes += ng.lastNodeCount;
				qs += ng.lastQsNodes;
				ext += ng.lastExtensions;
			}
			final double s = (System.nanoTime() - t0) / 1e9;
			int same = 0;
			for (int i = 0; i < n; i++) {
				same += moves[c][i] == moves[0][i] ? 1 : 0;
			}
			System.out.printf("%-34s d%d: %6.3f s/pos, %7.0f nodi/pos (qs %4.1f%%), %5.1f estensioni/pos, %5.0f knodi/s, stessa mossa della cfg0 %d/%d%n", cfgs[c], depth, s / n, nodes / (double) n,
					nodes == 0 ? 0 : 100.0 * qs / nodes, ext / (double) n, nodes / s / 1000, same, n);
		}
	}
}
