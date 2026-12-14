use crate::arch::kernels;
use crate::backend::Cpu;
use crate::claim::{
    self, Claim, EqFoldedClaim, FoldedClaim, MainCoefficients, PowerRow, ProverClaim, ProverFoldedClaim,
    VerifierClaim, VerifierFoldedClaim,
};
use crate::error::Result;
use crate::field::Field;
use crate::gpu::Gpu;
use crate::hash::{Digest, Hasher};
use crate::oracle::{Opening, Oracle};
use crate::parameters::{MASK_LEN, Stage};
use crate::reed_solomon::RsField;
use crate::rng::Rng;
use crate::transcript::{Challenges, ProverTranscript, VerifierTranscript};
use crate::witness::{Committed, Message, Row, Witness};

pub struct CodeSwitch<'a> {
    pub cpu: &'a Cpu,
    pub source: &'a Stage,
    pub next: &'a Stage,
    pub next_is_last: bool,
    pub ood_pow_bits: u32,
    pub query_pow_bits: u32,
}

struct SwitchChallenges<F> {
    ood_point: F,
    pad_coefficients: Vec<F>,
    positions: Vec<usize>,
    batching: F,
}

pub(crate) struct OpenedSwitch<F> {
    challenges: SwitchChallenges<F>,
    ood_answer: F,
    opening: Opening<F>,
}

struct ClaimParts<F> {
    aux: Vec<F>,
    main_rows: Vec<(PowerRow<F>, Option<usize>)>,
    target: F,
}

fn square_pow2<F: Field>(mut value: F, log_exp: u32) -> F {
    assert!(log_exp <= 63);
    for _ in 0..log_exp {
        value = value.square();
    }
    assert!(log_exp < 64);
    value
}

fn merged_queries<'a, F: Field>(
    positions: &'a [usize],
    batching: F,
    opening: &'a Opening<F>,
) -> Vec<(usize, F, &'a [F])> {
    assert!(!positions.is_empty());
    let mut coefficient = batching;
    let mut entries: Vec<(usize, F, &'a [F])> = Vec::with_capacity(positions.len());
    for (column, &position) in opening.columns(positions).zip(positions) {
        coefficient *= batching;
        entries.push((position, coefficient, column));
    }
    entries.sort_unstable_by_key(|entry| entry.0);
    let mut write = 0usize;
    for read in 0..entries.len() {
        let (pos, coeff, col) = entries[read];
        if write > 0 && entries[write - 1].0 == pos {
            entries[write - 1].1 += coeff;
        } else {
            entries[write] = (pos, coeff, col);
            write += 1;
        }
    }
    entries.truncate(write);
    entries.retain(|entry| entry.1 != F::ZERO);
    assert!(entries.len() <= positions.len());
    entries
}

impl CodeSwitch<'_> {
    pub(crate) fn commit_and_open<F: RsField, H: Hasher>(
        &self,
        gpu: Option<&Gpu>,
        transcript: &mut ProverTranscript<H>,
        row: Row<F>,
        committed: &Committed<'_, F>,
        rng: &mut Rng,
    ) -> Result<(OpenedSwitch<F>, Witness<F>)> {
        assert!(committed.base_case_mask.is_none());
        assert_eq!(committed.oracle.shape(), (self.source.rows(), self.source.domain_size));
        let (challenges, ood_answer, witness) = self.commit_next(gpu, transcript, row, rng);
        let opening = committed.open(self.cpu, transcript, &challenges.positions, self.source.rows())?;
        Ok((OpenedSwitch { challenges, ood_answer, opening }, witness))
    }

    fn commit_next<F: RsField, H: Hasher>(
        &self,
        gpu: Option<&Gpu>,
        transcript: &mut ProverTranscript<H>,
        row: Row<F>,
        rng: &mut Rng,
    ) -> (SwitchChallenges<F>, F, Witness<F>) {
        let cpu = self.cpu;
        let zero_knowledge = self.source.is_zero_knowledge();
        assert_eq!(zero_knowledge, self.next.is_zero_knowledge());
        assert!(self.source.main_len.is_power_of_two());
        let (next_aux, carried_len) = if zero_knowledge {
            let mask = row.mask.as_ref().expect("zero-knowledge row carries a mask");
            let pad = rng.fields(self.source.pad_len);
            let carried_len = row.aux.len() + mask.len() + row.seed.len();
            let mut next_aux = Vec::with_capacity(carried_len + pad.len());
            next_aux.extend_from_slice(&row.aux);
            next_aux.extend_from_slice(mask);
            next_aux.extend_from_slice(&row.seed);
            next_aux.extend_from_slice(&pad);
            assert_eq!(next_aux.len(), carried_len + self.source.pad_len);
            (next_aux, carried_len)
        } else {
            assert!(self.source.pad_len == 0 && self.next.aux_len == 0);
            assert!(row.aux.is_empty() && row.mask.is_none() && row.seed.is_empty());
            (Vec::new(), 0)
        };
        let message = Message::new(self.next, row.main, next_aux, rng);
        let witness = Witness::commit::<H>(cpu, gpu, self.next, message, self.next_is_last, rng);
        transcript.send_digest(&witness.oracle.root());

        transcript.prove_work(cpu, self.ood_pow_bits);
        let ood_point = transcript.challenge_field();
        let (pad_coefficients, ood_answer) = if zero_knowledge {
            let pad_coefficients = transcript.challenge_nonzero_vector(self.source.pad_len);
            let main_eval = cpu.evaluate(&witness.message.main, ood_point);
            let carried_eval =
                kernels::eval_horner(cpu.isa(), &witness.message.aux[..carried_len], ood_point);
            let pad_eval = cpu.inner_product(&pad_coefficients, &witness.message.aux[carried_len..]);
            let ood_answer = main_eval
                + square_pow2(ood_point, self.source.main_len.trailing_zeros()) * carried_eval
                + pad_eval;
            (pad_coefficients, ood_answer)
        } else {
            (Vec::new(), cpu.evaluate(&witness.message.main, ood_point))
        };
        transcript.send_field(ood_answer);

        transcript.prove_work(cpu, self.query_pow_bits);
        let positions = transcript.challenge_positions(self.source.domain_size, self.source.queries);
        let batching = transcript.challenge_field();
        (SwitchChallenges { ood_point, pad_coefficients, positions, batching }, ood_answer, witness)
    }

    pub fn prove<F: RsField, H: Hasher>(
        &self,
        transcript: &mut ProverTranscript<H>,
        claim: ProverFoldedClaim<F>,
        row: Row<F>,
        oracle: &Oracle<F>,
        fold_challenges: &[F],
        rng: &mut Rng,
    ) -> (ProverClaim<F>, Witness<F>) {
        let (challenges, ood_answer, witness) = self.commit_next(None, transcript, row, rng);
        let opening = oracle.open(self.cpu, transcript, &challenges.positions, self.source.rows());
        let next = self.next_claim(claim, &challenges, ood_answer, &opening, fold_challenges);
        (next, witness)
    }

    pub fn verify<F: RsField, H: Hasher>(
        &self,
        transcript: &mut VerifierTranscript<H>,
        claim: VerifierFoldedClaim<F>,
        root: &Digest,
        fold_challenges: &[F],
    ) -> Result<(VerifierClaim<F>, Digest)> {
        let zero_knowledge = self.source.is_zero_knowledge();
        assert_eq!(zero_knowledge, self.next.is_zero_knowledge());
        let next_root = transcript.read_digest()?;

        transcript.check_work(self.ood_pow_bits)?;
        let ood_point = transcript.challenge_field();
        let pad_coefficients = if zero_knowledge {
            transcript.challenge_nonzero_vector(self.source.pad_len)
        } else {
            Vec::new()
        };
        let ood_answer: F = transcript.read_field()?;

        transcript.check_work(self.query_pow_bits)?;
        let positions = transcript.challenge_positions(self.source.domain_size, self.source.queries);
        let batching = transcript.challenge_field();
        let opening = Opening::read(
            self.cpu,
            transcript,
            root,
            self.source.domain_size,
            &positions,
            self.source.rows(),
            |_, _| Vec::new(),
        )?;

        let challenges = SwitchChallenges { ood_point, pad_coefficients, positions, batching };
        Ok((self.next_claim(claim, &challenges, ood_answer, &opening, fold_challenges), next_root))
    }

    fn build_baseline_rows<F: RsField>(
        &self,
        mut target: F,
        opened: (&SwitchChallenges<F>, F, &Opening<F>),
        fold_challenges: &[F],
    ) -> ClaimParts<F> {
        let (challenges, ood_answer, opening) = opened;
        assert!(!self.source.is_zero_knowledge() && !self.next.is_zero_knowledge());
        assert!(self.next.aux_len == 0 && challenges.pad_coefficients.is_empty());
        let ood_coeff = challenges.batching;
        let queries = merged_queries(&challenges.positions, ood_coeff, opening);
        let mut main_rows = Vec::with_capacity(1 + queries.len());
        main_rows.push((PowerRow { scale: ood_coeff, base: challenges.ood_point }, None));
        target += ood_coeff * ood_answer;
        let weights = self.cpu.eq_table(fold_challenges);
        for (position, coefficient, column) in queries {
            main_rows.push((PowerRow { scale: coefficient, base: F::point(position) }, Some(position)));
            target += coefficient * kernels::inner_product(self.cpu.isa(), column, &weights);
        }
        assert!(!main_rows.is_empty());
        ClaimParts { aux: Vec::new(), main_rows, target }
    }

    fn build_aux_and_rows<F: RsField>(
        &self,
        aux_form: &[F],
        mask_form: Option<&[F; MASK_LEN]>,
        mut target: F,
        opened: (&SwitchChallenges<F>, F, &Opening<F>),
        fold_challenges: &[F],
    ) -> ClaimParts<F> {
        let source = self.source;
        assert_eq!(source.is_zero_knowledge(), self.next.is_zero_knowledge());
        assert_eq!(mask_form.is_some(), source.is_zero_knowledge());
        let Some(mask_form) = mask_form else {
            assert!(aux_form.is_empty());
            return self.build_baseline_rows(target, opened, fold_challenges);
        };
        let (challenges, ood_answer, opening) = opened;
        let isa = self.cpu.isa();
        assert_eq!(source.mask_len, MASK_LEN);
        assert!(source.main_len.is_power_of_two());
        let mask_at = source.aux_len;
        let seed_at = mask_at + MASK_LEN;
        let pad_at = seed_at + source.seed_len;
        let main_log = source.main_len.trailing_zeros();

        let mut aux = vec![F::ZERO; self.next.rows() * self.next.aux_len];
        aux[..mask_at].copy_from_slice(aux_form);
        aux[mask_at..seed_at].copy_from_slice(mask_form);

        let ood_coeff = challenges.batching;
        let x = challenges.ood_point;
        let queries = merged_queries(&challenges.positions, ood_coeff, opening);
        let mut main_rows = Vec::with_capacity(1 + queries.len());
        main_rows.push((PowerRow { scale: ood_coeff, base: x }, None));
        kernels::add_powers_slice(isa, &mut aux[..pad_at], x, ood_coeff * square_pow2(x, main_log));
        kernels::add_scaled_slice(isa, &mut aux[pad_at..], &challenges.pad_coefficients, ood_coeff);
        target += ood_coeff * ood_answer;

        let weights = self.cpu.eq_table(fold_challenges);
        for (position, coefficient, column) in queries {
            let z = F::point(position);
            kernels::add_powers_slice(isa, &mut aux[seed_at..pad_at], z, coefficient);
            let after_seed = coefficient * z.pow(source.seed_len as u64);
            aux[mask_at] += after_seed;
            let after_mask_one = after_seed * z;
            aux[mask_at + 1] += after_mask_one;
            let after_mask = after_mask_one * z;
            main_rows.push((PowerRow { scale: after_mask, base: z }, Some(position)));
            if mask_at > 0 {
                let aux_scale = after_mask * square_pow2(z, main_log);
                kernels::add_powers_slice(isa, &mut aux[..mask_at], z, aux_scale);
            }
            target += coefficient * kernels::inner_product(isa, column, &weights);
        }
        ClaimParts { aux, main_rows, target }
    }

    fn next_claim<F: RsField, M: MainCoefficients<F>>(
        &self,
        claim: FoldedClaim<F, M>,
        challenges: &SwitchChallenges<F>,
        ood_answer: F,
        opening: &Opening<F>,
        fold_challenges: &[F],
    ) -> Claim<F, M> {
        let FoldedClaim { mut main, aux: aux_form, mask: mask_form, target } = claim;
        let parts = self.build_aux_and_rows(
            &aux_form,
            mask_form.as_ref(),
            target,
            (challenges, ood_answer, opening),
            fold_challenges,
        );
        main.add_power_rows_positioned(self.cpu, &parts.main_rows);
        Claim { main, aux: parts.aux, target: parts.target }
    }

    pub(crate) fn finish_from_eq<F: RsField>(
        &self,
        gpu: Option<&Gpu>,
        claim: &EqFoldedClaim<F>,
        opened: &OpenedSwitch<F>,
        fold_challenges: &[F],
        next_main: &[F],
    ) -> (ProverClaim<F>, (F, F)) {
        assert_eq!(claim.eq.len(), next_main.len());
        let parts = self.build_aux_and_rows(
            &[],
            claim.mask.as_ref(),
            claim.target,
            (&opened.challenges, opened.ood_answer, &opened.opening),
            fold_challenges,
        );
        let (main, round0) = claim::materialize_and_round_from_eq(
            self.cpu,
            gpu,
            &claim.eq,
            claim.scale,
            &parts.main_rows,
            next_main,
        );
        assert_eq!(main.len(), next_main.len());
        (Claim { main, aux: parts.aux, target: parts.target }, round0)
    }

    pub(crate) fn finish_from_dense<F: RsField>(
        &self,
        gpu: Option<&Gpu>,
        claim: ProverFoldedClaim<F>,
        main_scale: F,
        opened: &OpenedSwitch<F>,
        fold_challenges: &[F],
        next_main: &[F],
    ) -> (ProverClaim<F>, (F, F)) {
        let FoldedClaim { mut main, aux: aux_form, mask: mask_form, target } = claim;
        assert_eq!(main.len(), next_main.len());
        let parts = self.build_aux_and_rows(
            &aux_form,
            mask_form.as_ref(),
            target,
            (&opened.challenges, opened.ood_answer, &opened.opening),
            fold_challenges,
        );
        let round0 = claim::scale_add_powers_and_round(
            self.cpu,
            gpu,
            &mut main,
            main_scale,
            &parts.main_rows,
            next_main,
        );
        assert_eq!(main.len(), next_main.len());
        (Claim { main, aux: parts.aux, target: parts.target }, round0)
    }
}
