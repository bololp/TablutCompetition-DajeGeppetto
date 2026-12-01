package it.unibo.ai.didattica.competition.tablut.aiplayer;

/**
 * Estensioni della ricerca di {@link Negamax}: QUIESCENZA e ESTENSIONE DELLE MINACCE. Tutto spento nel default ({@link #OFF}): con {@code OFF} la ricerca e' quella
 * di prima, nodo per nodo. Si attivano con {@code Negamax.setExtensions} e, nel client, con l'argomento {@code ext=SPEC}.
 *
 * <h3>Quiescenza ({@code qs})</h3>
 * A profondita' 0, invece di valutare subito, si continua SOLO con le mosse tattiche: catture (di 1-3 pedine) e mosse che vincono subito (fuga del Re, cattura
 * del Re), riconosciute senza eseguirle da {@code FastState.tacticalValue}. Il lato al tratto puo' sempre "fermarsi" (valore della posizione, <i>stand-pat</i>):
 * la valutazione statica fa da limite inferiore. Dopo al piu' {@code qs.depth} semi-mosse tattiche si valuta. Cosi' la ricerca non si ferma a meta' di uno scambio
 * (la pedina appena mossa che puo' essere mangiata, la cattura che si puo' ripagare) e un foglio col Bianco al tratto e una via libera per il Re vale una vittoria.
 * I valori di quiescenza non entrano nella TT. Un punteggio di vittoria da quiescenza e' sempre vero: nasce solo da una mossa che vince subito. Con {@code qs.evade} il lato
 * al tratto che e' MINACCIATO (Nero con il Re che ha una via libera al bordo) non puo' fermarsi: si cercano tutte le mosse (le "parate"), come uno scacco, ma solo nelle
 * prime {@link #QS_EVADE_PLIES} semi-mosse di quiescenza (oltre vale lo stand-pat).
 *
 * <h3>Estensione delle minacce ({@code ext})</h3>
 * Un nodo in cui il lato al tratto e' minacciato di perdere alla mossa successiva (Nero al tratto col Re con una via libera al bordo; con {@code ext.white} anche
 * Bianco al tratto con una pedina nera adiacente al Re) si cerca UN ply piu' a fondo, al massimo {@code ext.max} volte per percorso e solo se la profondita'
 * residua e' almeno {@code ext.mindepth}. E' l'analogo dell'estensione di scacco: le sole mosse che parano la minaccia vengono viste anche se l'orizzonte e' li'.
 *
 * <h3>Specifica</h3>
 * Elenco separato da virgole: {@code off}, {@code all} (qs + ext con i valori predefiniti), {@code qs}, {@code ext}, {@code qs.evade}, {@code ext.white},
 * {@code qs.depth=N} (1..16, predef. 4), {@code ext.max=N} (1..4, predef. 2), {@code ext.mindepth=N} (0..40, predef. 0). Esempi: {@code qs}, {@code ext,ext.max=3},
 * {@code all,qs.depth=6,qs.evade}.
 * <p>
 * Interazione con le altre tecniche: la TT memorizza la profondita' ESTESA (come per ogni estensione); la mossa nulla e l'LMR gia' non agiscono sui nodi forzanti
 * (la minaccia dell'estensione e' un sottoinsieme di quella condizione), quindi non si sommano; l'aspirazione e il PVS non cambiano; killer/history usano il ply vero
 * (come con LMR/mossa nulla); la sessione NNUE incrementale vede le mosse di quiescenza come mosse normali (push/unmake a pila).
 */
public final class ExtensionOptions {

	/** Con {@code qs.evade} le parate (tutte le mosse) sono ammesse solo nelle prime semi-mosse di quiescenza: senza limite l'albero esplode (30^qs.depth). */
	public static final int QS_EVADE_PLIES = 2;

	public static final ExtensionOptions OFF = new ExtensionOptions(false, false, 4, false, 2, 0, false);

	public final boolean qs, threat;
	public final int qsDepth;
	public final boolean qsEvade;
	public final int extMax, extMinDepth;
	public final boolean extWhite;

	public ExtensionOptions(boolean qs, boolean threat, int qsDepth, boolean qsEvade, int extMax, int extMinDepth, boolean extWhite) {
		if (qsDepth < 1 || qsDepth > 16) {
			throw new IllegalArgumentException("qs.depth deve essere in [1,16]: " + qsDepth);
		}
		if (extMax < 1 || extMax > 4) {
			throw new IllegalArgumentException("ext.max deve essere in [1,4]: " + extMax);
		}
		if (extMinDepth < 0 || extMinDepth > 40) {
			throw new IllegalArgumentException("ext.mindepth deve essere in [0,40]: " + extMinDepth);
		}
		this.qs = qs;
		this.threat = threat;
		this.qsDepth = qsDepth;
		this.qsEvade = qsEvade;
		this.extMax = extMax;
		this.extMinDepth = extMinDepth;
		this.extWhite = extWhite;
	}

	public boolean any() {
		return qs || threat;
	}

	/** Piani in piu' che la ricerca puo' scendere oltre {@code maxDepth}: estensioni sul percorso + semi-mosse di quiescenza (dimensiona gli stack). */
	public int extraPlies() {
		return (threat ? extMax : 0) + (qs ? qsDepth : 0);
	}

	public static ExtensionOptions parse(String spec) {
		if (spec == null || spec.trim().isEmpty()) {
			throw new IllegalArgumentException("specifica delle estensioni vuota (usare 'off' per spegnere)");
		}
		boolean qs = false, ext = false, evade = false, white = false;
		int qd = OFF.qsDepth, em = OFF.extMax, emd = OFF.extMinDepth;
		for (String raw : spec.split(",", -1)) {
			final String tok = raw.trim().toLowerCase();
			if (tok.isEmpty()) {
				throw new IllegalArgumentException("elemento vuoto in '" + spec + "'");
			}
			final int eq = tok.indexOf('=');
			if (eq < 0) {
				switch (tok) {
				case "off":
					break;
				case "all":
					qs = ext = true;
					break;
				case "qs":
					qs = true;
					break;
				case "ext":
					ext = true;
					break;
				case "qs.evade":
					evade = true;
					break;
				case "ext.white":
					white = true;
					break;
				default:
					throw new IllegalArgumentException("token sconosciuto '" + tok + "' (ammessi: off, all, qs, ext, qs.evade, ext.white, chiave=valore)");
				}
				continue;
			}
			final String k = tok.substring(0, eq);
			final int v;
			try {
				v = Integer.parseInt(tok.substring(eq + 1));
			} catch (NumberFormatException e) {
				throw new IllegalArgumentException("valore non numerico in '" + tok + "'");
			}
			switch (k) {
			case "qs.depth":
				qd = v;
				break;
			case "ext.max":
				em = v;
				break;
			case "ext.mindepth":
				emd = v;
				break;
			default:
				throw new IllegalArgumentException("parametro sconosciuto '" + k + "'");
			}
		}
		return new ExtensionOptions(qs, ext, qd, evade, em, emd, white);
	}

	@Override
	public String toString() {
		if (!any()) {
			return "off";
		}
		final StringBuilder sb = new StringBuilder();
		if (qs) {
			sb.append("qs,qs.depth=").append(qsDepth).append(qsEvade ? ",qs.evade" : "");
		}
		if (threat) {
			sb.append(sb.length() > 0 ? "," : "").append("ext,ext.max=").append(extMax).append(",ext.mindepth=").append(extMinDepth).append(extWhite ? ",ext.white" : "");
		}
		return sb.toString();
	}

	@Override
	public boolean equals(Object o) {
		if (this == o) {
			return true;
		}
		if (!(o instanceof ExtensionOptions)) {
			return false;
		}
		final ExtensionOptions e = (ExtensionOptions) o;
		return qs == e.qs && threat == e.threat && qsDepth == e.qsDepth && qsEvade == e.qsEvade && extMax == e.extMax && extMinDepth == e.extMinDepth && extWhite == e.extWhite;
	}

	@Override
	public int hashCode() {
		int h = (qs ? 1 : 0) | (threat ? 2 : 0) | (qsEvade ? 4 : 0) | (extWhite ? 8 : 0);
		for (int v : new int[] { qsDepth, extMax, extMinDepth }) {
			h = h * 31 + v;
		}
		return h;
	}
}
