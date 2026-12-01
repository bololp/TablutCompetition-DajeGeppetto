package it.unibo.ai.didattica.competition.tablut.aiplayer;

import java.util.Random;

import it.unibo.ai.didattica.competition.tablut.engine.BoardConstants;
import it.unibo.ai.didattica.competition.tablut.engine.FastState;
import it.unibo.ai.didattica.competition.tablut.engine.Move;
import it.unibo.ai.didattica.competition.tablut.engine.PositionHistory;
import it.unibo.ai.didattica.competition.tablut.engine.UndoInfo;
import it.unibo.ai.didattica.competition.tablut.selftest.TestPositions;

/**
 * Test di quiescenza ed estensione delle minacce ({@link ExtensionOptions}, {@link Negamax#setExtensions}).
 * <ol>
 * <li>specifica: parse, errori, uguaglianza;</li>
 * <li>spente = come prima (stessi nodi e punteggio di una ricerca senza {@code setExtensions});</li>
 * <li>ORACOLO INDIPENDENTE: un minimax puro, scritto qui senza alpha-beta, TT, PVS ne ordinamento, che implementa la definizione di quiescenza/estensione dichiarata
 * nel javadoc e la ripetizione dell'albero; con TT e PVS spente il punteggio di {@link Negamax} deve coincidere con quello dell'oracolo su posizioni casuali e
 * molte combinazioni di opzioni (le vittorie solo nel segno: la loro distanza dipende dall'iterazione in cui vengono trovate);</li>
 * <li>tattica: posizioni dove una forchetta vince in 3 semi-mosse, che la ricerca a profondita' 2 senza estensioni non vede e con quiescenza o estensione si;</li>
 * <li>integrazione: sessione NNUE incrementale = valutazione completa, TT + PVS + potatura {@code all}, Lazy SMP, stack molto piu' profondi di {@code maxDepth}, tempo.</li>
 * </ol>
 * Uso: {@code ExtensionCheck [posizioni] [seme]}.
 */
public class ExtensionCheck {

	private static int failures = 0;
	private static long checks = 0;

	private static void check(boolean c, String m) {
		checks++;
		if (!c) {
			failures++;
			if (failures <= 30) {
				System.out.println("FAIL - " + m);
			}
		}
	}

	private static final double WIN = Negamax.WIN_SCORE;

	// ====================================================================== oracolo

	private static final class Oracle {
		final Evaluator ev;
		final ExtensionOptions o;
		final long[] keys = new long[3 * 256];
		int len, base;
		final int[][] buf = new int[64][FastState.MAX_MOVES];
		long nodes;

		Oracle(Evaluator ev, ExtensionOptions o) {
			this.ev = ev;
			this.o = o;
		}

		/** Minaccia, riscritta qui con le coordinate (riga/colonna) invece degli offset di FastState. */
		boolean forcingRC(FastState s) {
			final int k = s.kingSquare;
			if (k < 0) {
				return false;
			}
			final int r = k / 9, c = k % 9;
			if (s.turn == BoardConstants.BLACK_TURN) {
				final int[][] dirs = { { -1, 0 }, { 1, 0 }, { 0, -1 }, { 0, 1 } };
				for (int[] d : dirs) {
					int rr = r + d[0], cc = c + d[1];
					boolean any = false, clear = true;
					while (rr >= 0 && rr < 9 && cc >= 0 && cc < 9) {
						any = true;
						if (s.board[rr * 9 + cc] != BoardConstants.EMPTY) {
							clear = false;
							break;
						}
						rr += d[0];
						cc += d[1];
					}
					if (any && clear) {
						return true;
					}
				}
				return false;
			}
			final int[][] dirs = { { -1, 0 }, { 1, 0 }, { 0, -1 }, { 0, 1 } };
			for (int[] d : dirs) {
				final int rr = r + d[0], cc = c + d[1];
				if (rr >= 0 && rr < 9 && cc >= 0 && cc < 9 && s.board[rr * 9 + cc] == BoardConstants.BLACK) {
					return true;
				}
			}
			return false;
		}

		boolean threatenedRC(FastState s) {
			return (s.turn == BoardConstants.BLACK_TURN || o.extWhite) && forcingRC(s);
		}

		/** Valore del nodo dal punto di vista di chi ha il tratto (negamax a colori). */
		double node(FastState s, int depth, int e, int ply) {
			nodes++;
			if (s.winner != FastState.WINNER_NONE) {
				final int wd = Math.max(depth, 0);
				final int p = s.turn == BoardConstants.WHITE_TURN ? 1 : -1;
				if (s.winner == FastState.WINNER_WHITE) {
					return p * (WIN + wd);
				}
				if (s.winner == FastState.WINNER_BLACK) {
					return p * -(WIN + wd);
				}
				return 0;
			}
			if (o.threat && depth >= o.extMinDepth && e < o.extMax && threatenedRC(s)) {
				depth++;
				e++;
			}
			final int p = s.turn == BoardConstants.WHITE_TURN ? 1 : -1;
			if (depth < 0 || (depth == 0 && o.qs)) {
				return qs(s, depth, e, ply, p);
			}
			if (depth == 0) {
				return p * Negamax.clampEval(ev.evaluate(s));
			}
			final int[] moves = buf[ply];
			final int n = s.generateMoves(moves);
			if (n == 0) {
				return p * (s.turn == BoardConstants.WHITE_TURN ? -(WIN + depth) : (WIN + depth));
			}
			double best = Double.NEGATIVE_INFINITY;
			final UndoInfo u = new UndoInfo();
			final int[] mv = java.util.Arrays.copyOf(moves, n); // il buffer del ply puo' essere riusato dai figli? no: uno per ply; copia per sicurezza
			for (int i = 0; i < n; i++) {
				best = Math.max(best, -child(s, mv[i], depth - 1, e, ply, u));
			}
			return best;
		}

		double qs(FastState s, int depth, int e, int ply, int p) {
			final int[] moves = buf[ply];
			final int n = s.generateMoves(moves);
			if (n == 0) {
				return p * (s.turn == BoardConstants.WHITE_TURN ? -WIN : WIN);
			}
			final double standPat = p * Negamax.clampEval(ev.evaluate(s));
			final boolean evade = o.qsEvade && -depth < ExtensionOptions.QS_EVADE_PLIES && threatenedRC(s);
			double best = evade ? Double.NEGATIVE_INFINITY : standPat;
			if (-depth >= o.qsDepth) {
				return evade ? standPat : best;
			}
			final int[] mv = java.util.Arrays.copyOf(moves, n);
			final UndoInfo u = new UndoInfo();
			for (int i = 0; i < n; i++) {
				if (evade || s.tacticalValue(mv[i]) > 0) {
					best = Math.max(best, -child(s, mv[i], depth - 1, e, ply, u));
				}
			}
			return best;
		}

		double child(FastState s, int move, int depth, int e, int ply, UndoInfo u) {
			s.makeMove(move, u);
			final long k0 = s.key0, k1 = s.key1, k2 = s.key2;
			double v;
			if (u.wasCapture()) {
				final int sl = len, sb = base;
				base = len;
				push(k0, k1, k2);
				v = node(s, depth, e, ply + 1);
				len = sl;
				base = sb;
			} else if (contains(k0, k1, k2)) {
				v = 0;
			} else {
				push(k0, k1, k2);
				v = node(s, depth, e, ply + 1);
				len--;
			}
			s.unmakeMove(move, u);
			return v;
		}

		void push(long a, long b, long c) {
			keys[3 * len] = a;
			keys[3 * len + 1] = b;
			keys[3 * len + 2] = c;
			len++;
		}

		boolean contains(long a, long b, long c) {
			for (int i = base; i < len; i++) {
				if (keys[3 * i] == a && keys[3 * i + 1] == b && keys[3 * i + 2] == c) {
					return true;
				}
			}
			return false;
		}

		/** Valore minimax della radice (la radice non si estende: come in {@link Negamax}, che chiama exploreChild dai figli). */
		double root(FastState s, int depth) {
			final int[] moves = new int[FastState.MAX_MOVES];
			final int n = s.generateMoves(moves);
			len = 0;
			base = 0;
			push(s.key0, s.key1, s.key2);
			double best = Double.NEGATIVE_INFINITY;
			final UndoInfo u = new UndoInfo();
			for (int i = 0; i < n; i++) {
				best = Math.max(best, -child(s, moves[i], depth - 1, 0, 0, u));
			}
			return best;
		}
	}

	private static boolean hasImmediateWin(FastState s) {
		final int[] m = new int[FastState.MAX_MOVES];
		final int n = s.generateMoves(m);
		for (int i = 0; i < n; i++) {
			if (s.tacticalValue(m[i]) == FastState.TACT_WIN) {
				return true;
			}
		}
		return false;
	}

	/** Valore del Bianco -> valore dal punto di vista di chi muove, come {@code lastScore}. */
	private static Negamax plainSearcher(Evaluator ev, int depth, ExtensionOptions o) {
		final Negamax n = new Negamax(ev, depth, false, 1 << 10, false, Negamax.ORDER_NONE, 1);
		n.setSafetyMarginMillis(0);
		if (o != null) {
			n.setExtensions(o);
		}
		return n;
	}

	private static final long BIG = 100_000_000L;

	private static void testSpec() {
		check(ExtensionOptions.parse("off").equals(ExtensionOptions.OFF) && !ExtensionOptions.OFF.any() && ExtensionOptions.OFF.extraPlies() == 0, "off");
		final ExtensionOptions a = ExtensionOptions.parse("all");
		check(a.qs && a.threat && a.qsDepth == 4 && a.extMax == 2 && a.extMinDepth == 0 && !a.qsEvade && !a.extWhite && a.extraPlies() == 6, "all");
		final ExtensionOptions b = ExtensionOptions.parse("qs,qs.depth=7,qs.evade,ext,ext.max=3,ext.mindepth=2,ext.white");
		check(b.qs && b.threat && b.qsDepth == 7 && b.qsEvade && b.extMax == 3 && b.extMinDepth == 2 && b.extWhite && b.extraPlies() == 10, "chiavi e flag");
		check(ExtensionOptions.parse(b.toString()).equals(b) && ExtensionOptions.parse(a.toString()).equals(a) && ExtensionOptions.parse("qs").hashCode() == ExtensionOptions.parse("QS").hashCode(), "toString -> parse e' un punto fisso");
		check(ExtensionOptions.parse("qs").extraPlies() == 4 && ExtensionOptions.parse("ext").extraPlies() == 2, "extraPlies di una sola tecnica");
		for (String bad : new String[] { "", " ", "qs,", "pippo", "qs.depth=0", "qs.depth=17", "ext.max=0", "ext.max=5", "ext.mindepth=-1", "qs.depth=x", "foo=3" }) {
			boolean threw = false;
			try {
				ExtensionOptions.parse(bad);
			} catch (IllegalArgumentException e) {
				threw = true;
			}
			check(threw, "specifica non valida rifiutata: '" + bad + "'");
		}
	}

	private static final String[] SPECS = { "qs", "qs,qs.depth=1", "qs,qs.depth=2", "qs,qs.evade,qs.depth=2", "ext", "ext,ext.max=1", "ext,ext.max=3", "ext,ext.mindepth=1", "ext,ext.white", "all",
			"all,qs.evade,ext.white,qs.depth=2", "all,qs.depth=8,ext.max=4" };

	private static void testOracle(Random rnd, int positions) {
		final Evaluator[] evs = { new SimpleEvaluator(), new NnueEvaluator(NnueNetwork.random(16, 8, 4)) };
		int compared = 0, wins = 0;
		for (String spec : SPECS) {
			final ExtensionOptions o = ExtensionOptions.parse(spec);
			for (int i = 0; i < positions; i++) {
				final FastState root = FastState.fromState(TestPositions.randomPosition(rnd));
				if (root.winner != FastState.WINNER_NONE || hasImmediateWin(root)) {
					continue;
				}
				final int maxD = o.qs || (o.threat && (o.extMax > 2 || o.extWhite)) ? 1 : 2; // l'oracolo e' minimax puro (senza alpha-beta): con la quiescenza solo profondita' 1
				final int depth = 1 + rnd.nextInt(maxD);
				final Evaluator ev = evs[rnd.nextInt(evs.length)];
				final Oracle or = new Oracle(ev, o);
				final double expected = or.root(FastState.copyOf(root), depth);
				final Negamax ng = plainSearcher(ev, depth, o);
				final int m = ng.findBestMove(FastState.copyOf(root), BIG, PositionHistory.empty());
				if (m == Move.NONE) {
					continue;
				}
				compared++;
				// il punteggio di lastScore e' a colori del lato al tratto della radice, come l'oracolo
				if (Math.abs(expected) >= WIN) {
					wins++;
					check(Math.abs(ng.lastScore) >= WIN && Math.signum(ng.lastScore) == Math.signum(expected), "[" + spec + "] d" + depth + ": oracolo " + expected + " (vittoria) contro Negamax " + ng.lastScore);
				} else {
					check(Math.abs(ng.lastScore - expected) < 1e-9, "[" + spec + "] d" + depth + ": oracolo " + expected + " contro Negamax " + ng.lastScore);
				}
			}
		}
		System.out.println("  oracolo: " + compared + " ricerche confrontate (" + wins + " con vittoria forzata)");
		check(compared > SPECS.length * positions / 2, "abbastanza confronti (" + compared + ")");
	}

	private static void testOffIsOff(Random rnd, int positions) {
		final Evaluator ev = new NnueEvaluator(NnueNetwork.random(16, 8, 6));
		for (int i = 0; i < positions; i++) {
			final FastState root = FastState.fromState(TestPositions.randomPosition(rnd));
			if (root.winner != FastState.WINNER_NONE) {
				continue;
			}
			final Negamax a = new Negamax(ev, 4, true, 1 << 14, true, Negamax.ORDER_DEFAULT, 1);
			final Negamax b = new Negamax(ev, 4, true, 1 << 14, true, Negamax.ORDER_DEFAULT, 1);
			b.setExtensions(ExtensionOptions.OFF);
			final Negamax c = new Negamax(ev, 4, true, 1 << 14, true, Negamax.ORDER_DEFAULT, 1);
			c.setExtensions(ExtensionOptions.parse("qs,ext")).setExtensions(null); // acceso e poi spento: stato residuo = nessuno
			final int ma = a.findBestMove(FastState.copyOf(root), BIG, PositionHistory.empty());
			final int mb = b.findBestMove(FastState.copyOf(root), BIG, PositionHistory.empty());
			final int mc = c.findBestMove(FastState.copyOf(root), BIG, PositionHistory.empty());
			check(ma == mb && ma == mc && a.lastScore == b.lastScore && a.lastScore == c.lastScore && a.lastNodeCount == b.lastNodeCount && a.lastNodeCount == c.lastNodeCount
					&& b.lastQsNodes == 0 && b.lastExtensions == 0 && c.lastQsNodes == 0 && c.lastExtensions == 0, "pos " + i + ": con le estensioni spente la ricerca e' identica (nodi " + a.lastNodeCount + "/" + b.lastNodeCount + "/" + c.lastNodeCount + ")");
		}
	}

	private static void testFork(Random rnd) {
		final Evaluator ev = new SimpleEvaluator();
		int found = 0, tried = 0;
		final ExtensionOptions qs = ExtensionOptions.parse("qs"), ext = ExtensionOptions.parse("ext"), all = ExtensionOptions.parse("all");
		while (found < 6 && tried < 60000) {
			tried++;
			final FastState root = FastState.fromState(TestPositions.randomPosition(rnd));
			if (root.winner != FastState.WINNER_NONE || root.turn != BoardConstants.WHITE_TURN || hasImmediateWin(root)) {
				continue;
			}
			final Negamax p3 = plainSearcher(ev, 3, null);
			p3.findBestMove(FastState.copyOf(root), BIG, PositionHistory.empty());
			if (p3.lastScore < WIN) {
				continue;
			}
			final Negamax p2 = plainSearcher(ev, 2, null);
			p2.findBestMove(FastState.copyOf(root), BIG, PositionHistory.empty());
			if (p2.lastScore >= WIN) {
				continue; // gia' vista a profondita' 2: non e' un caso utile
			}
			found++;
			for (ExtensionOptions o : new ExtensionOptions[] { qs, ext, all }) {
				final Negamax n = plainSearcher(ev, 2, o);
				n.findBestMove(FastState.copyOf(root), BIG, PositionHistory.empty());
				check(n.lastScore >= WIN, "forchetta in 3 semi-mosse non vista a profondita' 2 senza estensioni, vista con [" + o + "]: " + n.lastScore);
			}
		}
		System.out.println("  forchette: " + found + " trovate in " + tried + " posizioni");
		check(found >= 3, "servono almeno 3 forchette di prova (" + found + ")");
	}

	/** Valutatore non incrementale: Negamax non crea sessioni. */
	private static final class FullOnly implements Evaluator {
		final Evaluator inner;

		FullOnly(Evaluator inner) {
			this.inner = inner;
		}

		@Override
		public double evaluate(FastState s) {
			return inner.evaluate(s);
		}
	}

	private static void testIntegration(Random rnd, int positions) {
		final NnueEvaluator nn = new NnueEvaluator(NnueNetwork.random(24, 8, 9));
		final Evaluator full = new FullOnly(nn);
		final String[] cfgs = { "qs", "ext", "all", "all,qs.evade,ext.white,ext.max=4,qs.depth=8" };
		final String[] prunes = { "off", "all" };
		long qsNodes = 0, ext = 0, nodes = 0;
		for (int i = 0; i < positions; i++) {
			final FastState root = FastState.fromState(TestPositions.randomPosition(rnd));
			if (root.winner != FastState.WINNER_NONE) {
				continue;
			}
			for (String c : cfgs) {
				for (String pr : prunes) {
					final ExtensionOptions o = ExtensionOptions.parse(c);
					final PruningOptions po = PruningOptions.parse(pr);
					final int dd = c.contains("ext.max=4") ? 2 : 3; // la configurazione al massimo (parate, Bianco minacciato, 4 estensioni) esplode: profondita' piccola
					final Negamax a = new Negamax(nn, dd, true, 1 << 14, true, Negamax.ORDER_DEFAULT, 1);
					final Negamax b = new Negamax(full, dd, true, 1 << 14, true, Negamax.ORDER_DEFAULT, 1);
					a.setPruning(po).setExtensions(o);
					b.setPruning(po).setExtensions(o);
					final int ma = a.findBestMove(FastState.copyOf(root), BIG, PositionHistory.empty());
					final int mb = b.findBestMove(FastState.copyOf(root), BIG, PositionHistory.empty());
					check(ma == mb && a.lastScore == b.lastScore && a.lastNodeCount == b.lastNodeCount, "incrementale == completa con [" + c + "] e potatura " + pr + " (" + a.lastNodeCount + " contro " + b.lastNodeCount + " nodi)");
					check(a.incrementalFallbacksForTest() == 0, "nessuna ricostruzione di ripiego con [" + c + "] e potatura " + pr);
					final int n = root.generateMoves(new int[FastState.MAX_MOVES]);
					check(n == 0 || ma != Move.NONE, "restituisce una mossa legale");
					qsNodes += a.lastQsNodes;
					ext += a.lastExtensions;
					nodes += a.lastNodeCount;
				}
			}
		}
		System.out.println("  integrazione: " + nodes + " nodi totali, di cui " + qsNodes + " di quiescenza, " + ext + " estensioni concesse");
		check(qsNodes > 0 && ext > 0, "le due tecniche devono intervenire (qs " + qsNodes + ", ext " + ext + ")");

		// stack molto piu' profondi di maxDepth (maxDepth=1 con estensioni e quiescenza al massimo)
		final ExtensionOptions big = ExtensionOptions.parse("all,qs.depth=16,ext.max=4,qs.evade,ext.white");
		for (int i = 0; i < positions * 2; i++) {
			final FastState root = FastState.fromState(TestPositions.randomPosition(rnd, true));
			if (root.winner != FastState.WINNER_NONE) {
				continue;
			}
			for (int d = 1; d <= 3; d++) {
				final Negamax a = new Negamax(nn, d, true, 1 << 12, true, Negamax.ORDER_DEFAULT, 1);
				a.setExtensions(big);
				a.setSafetyMarginMillis(0);
				boolean ok = true;
				try {
					a.findBestMove(FastState.copyOf(root), 30, PositionHistory.empty()); // con tempo limitato: la prima discesa in profondita' basta a usare tutti i piani
				} catch (RuntimeException ex) {
					ok = false;
					System.out.println("eccezione: " + ex);
				}
				check(ok, "maxDepth=" + d + " con estensioni al massimo: nessuna eccezione sugli stack");
			}
		}

		// Lazy SMP: gli helper ricevono le estensioni (prima e dopo la creazione)
		final Negamax smp = new Negamax(nn, 4, true, 1 << 16, true, Negamax.ORDER_DEFAULT, 2).setThreads(3);
		smp.setExtensions(ExtensionOptions.parse("all")).setPruning(PruningOptions.parse("all"));
		for (int i = 0; i < 6; i++) {
			final FastState root = FastState.fromState(TestPositions.randomPosition(rnd));
			if (root.winner != FastState.WINNER_NONE || root.generateMoves(new int[FastState.MAX_MOVES]) == 0) {
				continue;
			}
			if (i == 3) {
				smp.setExtensions(ExtensionOptions.parse("qs,ext,ext.max=3")); // cambio con gli helper gia' vivi
			}
			final int m = smp.findBestMove(FastState.copyOf(root), 150, PositionHistory.empty());
			check(m != Move.NONE && smp.lastHelperErrors == 0, "Lazy SMP con estensioni: mossa restituita, nessun errore negli helper");
		}
		smp.shutdown();

		// tempo: la ricerca con quiescenza rispetta il budget
		final Negamax t = new Negamax(nn, 64, true, 1 << 16, true, Negamax.ORDER_DEFAULT, 1);
		t.setSafetyMarginMillis(0);
		t.setExtensions(ExtensionOptions.parse("all,qs.depth=8"));
		long worst = 0;
		for (int i = 0; i < 6; i++) {
			final FastState root = FastState.fromState(TestPositions.randomPosition(rnd));
			if (root.winner != FastState.WINNER_NONE) {
				continue;
			}
			final long t0 = System.currentTimeMillis();
			t.findBestMove(root, 120, PositionHistory.empty());
			worst = Math.max(worst, System.currentTimeMillis() - t0);
		}
		check(worst < 400, "con 120 ms di budget la ricerca con estensioni si ferma in tempo (peggiore " + worst + " ms)");
	}

	public static void main(String[] args) {
		final int positions = args.length > 0 ? Integer.parseInt(args[0]) : 25;
		final Random rnd = new Random(args.length > 1 ? Long.parseLong(args[1]) : 1L);
		final long t0 = System.currentTimeMillis();
		testSpec();
		testOffIsOff(rnd, positions);
		System.out.println("spente = come prima: ok (" + checks + " verifiche)");
		testOracle(rnd, positions);
		testFork(rnd);
		System.out.println("oracolo e forchette: ok (" + checks + " verifiche)");
		testIntegration(rnd, Math.max(4, positions / 3));
		System.out.printf("%s %d verifiche, %d errori, %.1f s ===%n", failures == 0 ? "=== EXTENSION CHECK OK:" : "=== FALLITO:", checks, failures, (System.currentTimeMillis() - t0) / 1000.0);
		System.exit(failures == 0 ? 0 : 1);
	}
}
