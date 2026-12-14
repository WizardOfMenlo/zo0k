#[cfg(not(any(target_pointer_width = "64", target_pointer_width = "32")))]
compile_error!("zo0k supports 32-bit and 64-bit targets only");

pub mod arch;
pub mod backend;
pub mod base_case;
pub mod blake3;
pub mod claim;
pub mod code_switch;
pub mod costs;
mod entropy;
pub mod error;
pub mod field;
pub mod gpu;
pub mod growth;
pub mod hash;
pub mod json;
pub mod keccak;
pub mod mask;
pub mod merkle;
pub mod oracle;
pub mod pages;
pub mod parallel;
pub mod parameters;
pub mod polynomial;
pub mod r1cs;
pub mod reed_solomon;
pub mod rng;
pub mod soundness;
pub mod sumcheck;
pub mod transcript;
pub mod tuning;
pub mod witness;

pub use backend::Cpu;
pub use error::{Error, Result};
pub use field::{Field, FieldSize, Gf2_128, Gf2_256};
pub use gpu::Gpu;
pub use hash::{Blake3, Digest, Hasher, Keccak256};
pub use parameters::{Layout, Parameters, StageParameters, Variant};
pub use reed_solomon::RsField;
pub use rng::Rng;
pub use witness::Witness;

use claim::{EqFactor, LinearForm, ProverClaim, VerifierClaim};
use code_switch::CodeSwitch;
use gpu::DeviceRows;
use gpu::cuda::plan::{self, Mains};
use oracle::Oracle;
use std::marker::PhantomData;
use transcript::{ProverTranscript, VerifierTranscript};
use witness::{Committed, Message};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Commitment(pub Digest);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof(pub Vec<u8>);

pub(crate) struct Finished {
    proof: Proof,
    devices: Vec<Gpu>,
}

impl Finished {
    fn new(proof: Proof, device: Option<Gpu>) -> Self {
        assert!(!proof.0.is_empty());
        let finished = Self { proof, devices: Vec::new() }.held_by(device);
        assert!(finished.devices.len() <= 1);
        finished
    }

    fn held_by(mut self, device: Option<Gpu>) -> Self {
        let before = self.devices.len();
        if let Some(gpu) = device
            && !self.devices.iter().any(|known| known.is_same(&gpu))
        {
            self.devices.push(gpu);
        }
        assert!(self.devices.len() >= before && self.devices.len() <= before + 1);
        self
    }

    pub(crate) fn release(self, verify: impl FnOnce(&Proof) -> Result<()>) -> Result<Proof> {
        let Self { proof, devices } = self;
        assert!(!proof.0.is_empty());
        if devices.is_empty() {
            return Ok(proof);
        }
        let Err(error) = verify(&proof) else {
            return Ok(proof);
        };
        for gpu in &devices {
            gpu.retire();
        }
        assert!(devices.iter().all(Gpu::is_retired));
        Err(Error::Device(format!("the gpu committed to a codeword that the verifier rejects: {error}")))
    }
}

struct FirstStage<F, H: Hasher> {
    transcript: ProverTranscript<H>,
    value: F,
    folded_claim: claim::EqFoldedClaim<F>,
    row: witness::Row<F>,
    challenges: Vec<F>,
}

struct Aid<'a, F> {
    held: &'a DeviceRows,
    marks: &'a [F],
    mains: Mains,
}

impl<F: Field> Aid<'_, F> {
    fn row_dots(&self, eq: &EqFactor<F>) -> Option<Vec<F>> {
        assert!(self.marks.len() == self.mains.rows && eq.len() == self.mains.len);
        let partials = self.held.row_dots(&eq.lo).ok()?;
        if !partials.len().is_multiple_of(self.mains.rows * eq.hi.len()) {
            return None;
        }
        let dots = plan::finish_dots(&self.mains, &partials, &eq.hi);
        assert_eq!(dots.len(), self.mains.rows);
        Some(dots)
    }

    fn fold_rows(&self, weights: &[F]) -> Option<Vec<F>> {
        assert!(weights.len() == self.mains.rows && self.mains.len >= 1);
        self.held.fold_rows(weights).ok().filter(|folded| folded.len() == self.mains.len)
    }

    fn agrees(
        &self,
        cpu: &Cpu,
        eq_suffix: &EqFactor<F>,
        folded_main: &[F],
        weights: &[F],
        (device_dots, device_folded): (Option<&[F]>, bool),
    ) -> bool {
        assert!(folded_main.len() == self.mains.len && weights.len() == self.mains.rows);
        assert!(device_dots.is_none_or(|dots| dots.len() == weights.len()));
        if device_dots.is_none() && !device_folded {
            return true;
        }
        let (marked, tied) = parallel::join(
            || {
                let point = claim::main_mark_point::<F>(self.mains.rows, self.mains.len);
                !device_folded || claim::folded_main_agrees(cpu, &point, folded_main, weights, self.marks)
            },
            || {
                device_dots
                    .is_none_or(|dots| claim::eq_dot_agrees(cpu, eq_suffix, folded_main, weights, dots))
            },
        );
        marked && tied
    }
}

pub(crate) struct DeferredLinearCheck<F> {
    pub(crate) folding_challenges: Vec<F>,
    pub(crate) scale: F,
    pub(crate) disclosed_main: Vec<F>,
    pub(crate) required: F,
}

pub struct Protocol<F, H> {
    parameters: Parameters,
    layout: Layout,
    cpu: Cpu,
    gpu: Option<Gpu>,
    types: PhantomData<fn() -> (F, H)>,
}

impl<F: RsField, H: Hasher> Protocol<F, H> {
    pub fn new(parameters: Parameters) -> Result<Self> {
        Self::with_variant(parameters, Variant::ZeroKnowledge)
    }

    pub fn with_variant(parameters: Parameters, variant: Variant) -> Result<Self> {
        let layout = Layout::new(&parameters, variant)?;
        soundness::analyze(&layout, &parameters, F::BITS)?;
        assert_eq!(layout.variant, variant);
        Ok(Self { parameters, layout, cpu: Cpu::detect(), gpu: None, types: PhantomData })
    }

    pub fn with_cpu(mut self, cpu: Cpu) -> Self {
        self.cpu = cpu;
        self
    }

    pub fn cpu(&self) -> &Cpu {
        &self.cpu
    }

    pub fn with_gpu(mut self, gpu: Gpu) -> Self {
        self.gpu = Some(gpu);
        self
    }

    pub fn gpu(&self) -> Option<&Gpu> {
        self.gpu.as_ref()
    }

    pub fn parameters(&self) -> &Parameters {
        &self.parameters
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn variant(&self) -> Variant {
        self.layout.variant
    }

    fn statement(&self, commitment: &Commitment, point: &[F], value: F) -> Vec<u8> {
        let suffix: &[u8] = match self.variant() {
            Variant::ZeroKnowledge => b"/",
            Variant::Baseline => b"/baseline/",
        };
        let mut bytes = [F::NAME.as_bytes(), b"/", H::NAME.as_bytes(), suffix].concat();
        bytes.extend(self.parameters.to_bytes());
        bytes.extend(commitment.0);
        assert!(F::BYTES <= 32);
        let mut encoding = [0u8; 32];
        for coordinate in point.iter().chain([&value]) {
            coordinate.write_bytes(&mut encoding[..F::BYTES]);
            bytes.extend_from_slice(&encoding[..F::BYTES]);
        }
        assert!(bytes.len() > commitment.0.len());
        bytes
    }

    pub fn check_address_space(&self) -> Result<()> {
        let needed = self.layout.prover_bytes_min(self.parameters.num_variables, F::BYTES);
        assert!(needed > F::BYTES as u64);
        if usize::try_from(needed).is_err() {
            return Err(Error::InvalidParameters(
                "the prover needs more memory than this target can address".into(),
            ));
        }
        Ok(())
    }

    pub fn commit(&self, table: Vec<F>, rng: &mut Rng) -> Result<(Commitment, Witness<F>)> {
        self.commit_with(table, rng, true)
    }

    pub(crate) fn commit_unmarked(&self, table: Vec<F>, rng: &mut Rng) -> Result<(Commitment, Witness<F>)> {
        self.commit_with(table, rng, false)
    }

    fn commit_with(&self, table: Vec<F>, rng: &mut Rng, marked: bool) -> Result<(Commitment, Witness<F>)> {
        self.check_address_space()?;
        if table.len() != 1 << self.parameters.num_variables {
            return Err(Error::InvalidInput("the table must have 2^num_variables entries"));
        }
        let first = &self.layout.stages[0];
        let is_last = self.layout.stages.len() == 1;
        assert!(first.rows() >= 1 && table.len() == first.rows() * first.main_len);
        let message = Message::new(first, table, Vec::new(), rng);
        let (cpu, gpu) = (&self.cpu, self.gpu.as_ref());
        let witness = if marked {
            Witness::commit_marked::<H>(cpu, gpu, first, message, is_last, rng)
        } else {
            Witness::commit::<H>(cpu, gpu, first, message, is_last, rng)
        };
        assert!(witness.fits(first, is_last) && (marked || witness.marks.is_none()));
        Ok((Commitment(witness.oracle.root()), witness))
    }

    fn prove_single_stage(
        &self,
        mut transcript: ProverTranscript<H>,
        folded_claim: &claim::EqFoldedClaim<F>,
        row: &witness::Row<F>,
        committed: &Committed<'_, F>,
        spent_main: Option<Vec<F>>,
    ) -> Result<Proof> {
        let first = &self.layout.stages[0];
        let mask = committed.base_case_mask;
        assert_eq!(self.layout.stages.len(), 1);
        assert_eq!(row.main.len(), first.main_len);
        assert_eq!(mask.is_some(), self.variant().is_zero_knowledge());
        let mask_eval = mask.map(|mask| {
            let claim_mask = folded_claim.mask.as_ref().expect("zero-knowledge claim carries a mask");
            let row_mask = mask.mask.as_ref().expect("zero-knowledge mask carries a mask");
            folded_claim.scale * folded_claim.eq.inner_product(&self.cpu, &mask.main)
                + self.cpu.inner_product(claim_mask, row_mask)
        });
        let (_, proof) = parallel::join(
            || drop(spent_main),
            || {
                match (mask, mask_eval) {
                    (Some(mask), Some(mask_eval)) => base_case::prove_with_mask_eval(
                        &self.cpu,
                        &mut transcript,
                        &self.parameters,
                        first,
                        mask_eval,
                        row,
                        mask,
                        committed,
                    )?,
                    (None, None) => base_case::prove_baseline(
                        &self.cpu,
                        &mut transcript,
                        &self.parameters,
                        first,
                        row,
                        committed,
                    )?,
                    _ => unreachable!("mask and mask_eval match"),
                }
                Ok(Proof(transcript.finish()))
            },
        );
        proof
    }

    pub fn prove(
        &self,
        commitment: &Commitment,
        witness: Witness<F>,
        point: &[F],
        rng: &mut Rng,
    ) -> Result<(F, Proof)> {
        if point.len() != self.parameters.num_variables {
            return Err(Error::InvalidInput("the point must have num_variables coordinates"));
        }
        let stages = &self.layout.stages;
        assert!(!stages.is_empty() && stages.len() == self.parameters.stages.len());
        if !witness.fits(&stages[0], stages.len() == 1) || witness.oracle.root() != commitment.0 {
            return Err(Error::InvalidInput(
                "the witness does not belong to this protocol and this commitment",
            ));
        }
        let (value, finished) = self.prove_evaluation(commitment, witness, point, rng)?;
        let proof = finished.release(|proof| self.verify(commitment, point, value, proof))?;
        assert!(!proof.0.is_empty());
        Ok((value, proof))
    }

    fn switch_from(&self, stage_index: usize) -> Option<CodeSwitch<'_>> {
        let stages = &self.layout.stages;
        assert!(stage_index < stages.len());
        assert_eq!(stages.len(), self.parameters.stages.len());
        let next = stages.get(stage_index + 1)?;
        Some(CodeSwitch {
            cpu: &self.cpu,
            source: &stages[stage_index],
            next,
            next_is_last: stage_index + 2 == stages.len(),
            ood_pow_bits: self.parameters.stages[stage_index].ood_pow_bits,
            query_pow_bits: self.parameters.pow_bits,
        })
    }

    fn aid<'a>(&self, oracle: &'a Oracle<F>, marks: Option<&'a [F]>) -> Option<Aid<'a, F>> {
        assert!(!self.layout.stages.is_empty());
        let first = &self.layout.stages[0];
        let (held, marks) = oracle.kept().zip(marks)?;
        let mains = Mains::new(first.rows(), first.main_len)?;
        let terms_min = held.gpu().main_terms_min::<F>(self.cpu.isa(), parallel::threads())?;
        let fits = held.kept_main() == Some((mains.rows, mains.len)) && marks.len() == mains.rows;
        assert!(mains.rows >= 1 && mains.len.is_power_of_two());
        (fits && mains.rows.saturating_mul(mains.len) >= terms_min).then_some(Aid { held, marks, mains })
    }

    fn first_stage(
        &self,
        commitment: &Commitment,
        point: &[F],
        message: &Message<F>,
        aid: Option<&Aid<'_, F>>,
    ) -> Option<FirstStage<F, H>> {
        let first = &self.layout.stages[0];
        assert!(point.len() == self.parameters.num_variables && first.folding <= point.len());
        let (prefix, suffix) = point.split_at(first.folding);
        let cpu = &self.cpu;
        let eq_prefix = cpu.eq_table(prefix);
        let eq_suffix = EqFactor::new(cpu, suffix);
        let device_dots = aid.and_then(|aid| aid.row_dots(&eq_suffix));
        let row_dots = match &device_dots {
            Some(dots) => dots.clone(),
            None => sumcheck::row_inner_products_factored(cpu, &message.main, &eq_suffix, first.rows()),
        };
        assert_eq!(row_dots.len(), eq_prefix.len());
        let value = cpu.inner_product(&eq_prefix, &row_dots);
        let mut transcript =
            ProverTranscript::new(&self.statement(commitment, point, value)).with_gpu(self.gpu.clone());
        let mut device_folded = false;
        let (folded_claim, row, challenges) = sumcheck::prove_evaluation(
            cpu,
            &mut transcript,
            eq_prefix,
            eq_suffix,
            row_dots,
            value,
            message,
            first.folding,
            self.parameters.stages[0].sumcheck_pow_bits,
            |weights| {
                let folded = aid.and_then(|aid| aid.fold_rows(weights));
                device_folded = folded.is_some();
                folded
            },
        );
        if let Some(aid) = aid {
            let weights = cpu.eq_table(&challenges);
            let from_device = (device_dots.as_deref(), device_folded);
            if !aid.agrees(cpu, &folded_claim.eq, &row.main, &weights, from_device) {
                aid.held.distrust();
                return None;
            }
        }
        assert!(aid.is_some() || (device_dots.is_none() && !device_folded));
        Some(FirstStage { transcript, value, folded_claim, row, challenges })
    }

    fn prove_evaluation(
        &self,
        commitment: &Commitment,
        witness: Witness<F>,
        point: &[F],
        rng: &mut Rng,
    ) -> Result<(F, Finished)> {
        let first = &self.layout.stages[0];
        let Witness { message, oracle, base_case_mask, marks } = witness;
        assert!(point.len() == self.parameters.num_variables);
        assert!(marks.as_ref().is_none_or(|marks| marks.len() == first.rows() && oracle.is_on_device()));
        let device = oracle.device().cloned();
        let aid = self.aid(&oracle, marks.as_deref());
        let aided = aid.as_ref().and_then(|aid| self.first_stage(commitment, point, &message, Some(aid)));
        let on_cpu = || self.first_stage(commitment, point, &message, None);
        let stage = aided.or_else(on_cpu).expect("the first stage on the cpu checks no device");
        let FirstStage { mut transcript, value, folded_claim, row, challenges } = stage;
        assert!(row.main.len() == first.main_len && challenges.len() == first.folding);
        let (spent_main, kept) = message.spent_or_kept(oracle.is_on_device());
        let committed = Committed {
            oracle: &oracle,
            stage: first,
            message: kept.as_ref(),
            base_case_mask: base_case_mask.as_ref(),
        };
        let Some(switch) = self.switch_from(0) else {
            let proof = self.prove_single_stage(transcript, &folded_claim, &row, &committed, spent_main)?;
            return Ok((value, Finished::new(proof, device)));
        };
        let (_, switched) = parallel::join(
            || drop(spent_main),
            || switch.commit_and_open(self.gpu.as_ref(), &mut transcript, row, &committed, rng),
        );
        let (opened, next_witness) = switched?;
        let (_, finished) = parallel::join(
            || drop((oracle, kept)),
            || {
                let (claim, round0) = switch.finish_from_eq(
                    self.gpu.as_ref(),
                    &folded_claim,
                    &opened,
                    &challenges,
                    &next_witness.message.main,
                );
                self.prove_remaining(transcript, claim, round0, next_witness, 1, rng)
            },
        );
        Ok((value, finished?.held_by(device)))
    }

    pub(crate) fn prove_linear_in_transcript(
        &self,
        transcript: ProverTranscript<H>,
        witness: Witness<F>,
        coeffs: Vec<F>,
        target: F,
        rng: &mut Rng,
    ) -> Result<Finished> {
        let stages = &self.layout.stages;
        if coeffs.len() != 1 << self.parameters.num_variables {
            return Err(Error::InvalidInput("the linear form must have 2^num_variables entries"));
        }
        if !witness.fits(&stages[0], stages.len() == 1) {
            return Err(Error::InvalidInput("the witness does not belong to this protocol"));
        }
        assert_eq!(coeffs.len(), witness.message.main.len());
        assert!(witness.message.aux.is_empty());
        let round0 = self.cpu.round_coefficients(&coeffs, &witness.message.main);
        let claim = ProverClaim { main: coeffs, aux: Vec::new(), target };
        self.prove_remaining(transcript, claim, round0, witness, 0, rng)
    }

    fn prove_final_stage(
        &self,
        mut transcript: ProverTranscript<H>,
        stage: &parameters::Stage,
        folded_claim: claim::ProverFoldedClaim<F>,
        main_scale: F,
        row: &witness::Row<F>,
        committed: &Committed<'_, F>,
    ) -> Result<Proof> {
        let base_case_mask = committed.base_case_mask;
        assert_eq!(base_case_mask.is_some(), self.variant().is_zero_knowledge());
        assert_eq!(row.main.len(), stage.main_len);
        let mask_eval = base_case_mask.map(|mask| {
            let claim_mask = folded_claim.mask.as_ref().expect("zero-knowledge claim carries a mask");
            let row_mask = mask.mask.as_ref().expect("zero-knowledge mask carries a mask");
            main_scale * self.cpu.inner_product(&folded_claim.main, &mask.main)
                + self.cpu.inner_product(&folded_claim.aux, &mask.aux)
                + self.cpu.inner_product(claim_mask, row_mask)
        });
        let (_, proof) = parallel::join(
            || drop(folded_claim),
            || {
                match (base_case_mask, mask_eval) {
                    (Some(mask), Some(mask_eval)) => base_case::prove_with_mask_eval(
                        &self.cpu,
                        &mut transcript,
                        &self.parameters,
                        stage,
                        mask_eval,
                        row,
                        mask,
                        committed,
                    )?,
                    (None, None) => base_case::prove_baseline(
                        &self.cpu,
                        &mut transcript,
                        &self.parameters,
                        stage,
                        row,
                        committed,
                    )?,
                    _ => unreachable!("mask and mask_eval match"),
                }
                Ok(Proof(transcript.finish()))
            },
        );
        proof
    }

    fn prove_remaining(
        &self,
        mut transcript: ProverTranscript<H>,
        claim: ProverClaim<F>,
        round0: (F, F),
        witness: Witness<F>,
        stage_index: usize,
        rng: &mut Rng,
    ) -> Result<Finished> {
        let parameters = &self.parameters;
        let stages = &self.layout.stages;
        assert!(stage_index < stages.len());
        assert_eq!(stages.len(), parameters.stages.len());
        let stage = &stages[stage_index];
        let Witness { message, oracle, base_case_mask, marks: _ } = witness;
        let device = oracle.device().cloned();
        let cpu = &self.cpu;
        let kept = oracle.is_on_device().then(|| message.copy_before_fold());
        let (folded_claim, main_scale, row, challenges) = sumcheck::prove_inner(
            cpu,
            &mut transcript,
            claim,
            message,
            stage.folding,
            parameters.stages[stage_index].sumcheck_pow_bits,
            Some(round0),
            false,
        );
        let committed = Committed {
            oracle: &oracle,
            stage,
            message: kept.as_ref(),
            base_case_mask: base_case_mask.as_ref(),
        };
        let Some(switch) = self.switch_from(stage_index) else {
            let proof =
                self.prove_final_stage(transcript, stage, folded_claim, main_scale, &row, &committed)?;
            return Ok(Finished::new(proof, device));
        };
        let (opened, next_witness) =
            switch.commit_and_open(self.gpu.as_ref(), &mut transcript, row, &committed, rng)?;
        let (_, finished) = parallel::join(
            || drop((oracle, kept)),
            || {
                let (next_claim, next_round0) = switch.finish_from_dense(
                    self.gpu.as_ref(),
                    folded_claim,
                    main_scale,
                    &opened,
                    &challenges,
                    &next_witness.message.main,
                );
                self.prove_remaining(transcript, next_claim, next_round0, next_witness, stage_index + 1, rng)
            },
        );
        Ok(finished?.held_by(device))
    }

    pub fn verify(&self, commitment: &Commitment, point: &[F], value: F, proof: &Proof) -> Result<()> {
        if point.len() != self.parameters.num_variables {
            return Err(Error::InvalidInput("the point must have num_variables coordinates"));
        }
        let statement = self.statement(commitment, point, value);
        let transcript = VerifierTranscript::<H>::new(&statement, &proof.0);
        let min_vars = self.layout.last().main_len.trailing_zeros() as usize;
        let claim = VerifierClaim::evaluation_with_min_vars(point, value, min_vars);
        self.verify_in_transcript(transcript, commitment, claim, false)?;
        Ok(())
    }

    pub(crate) fn verify_deferred_in_transcript(
        &self,
        transcript: VerifierTranscript<H>,
        commitment: &Commitment,
        target: F,
    ) -> Result<DeferredLinearCheck<F>> {
        let min_vars = self.layout.last().main_len.trailing_zeros() as usize;
        let main = LinearForm::zero_with_min_vars(self.parameters.num_variables, min_vars);
        let claim = VerifierClaim { main, aux: Vec::new(), target };
        self.verify_in_transcript(transcript, commitment, claim, true)?
            .ok_or(Error::InvalidProof("missing the deferred linear check"))
    }

    fn verify_in_transcript(
        &self,
        mut transcript: VerifierTranscript<H>,
        commitment: &Commitment,
        mut claim: VerifierClaim<F>,
        defer_initial_form: bool,
    ) -> Result<Option<DeferredLinearCheck<F>>> {
        if (transcript.remaining_len_bytes() as u64) < self.layout.proof_bytes_min(F::BYTES) {
            return Err(Error::InvalidProof("the proof is too short"));
        }
        let cpu = &self.cpu;
        let parameters = &self.parameters;
        let stages = &self.layout.stages;
        assert_eq!(stages.len(), parameters.stages.len());
        let mut root = commitment.0;
        let mut folding_challenges = Vec::new();
        let mut scale = F::ONE;
        for (index, stage) in stages.iter().enumerate() {
            let StageParameters { sumcheck_pow_bits, ood_pow_bits, .. } = parameters.stages[index];
            let (folded_claim, challenges, batching) = sumcheck::verify_with_batching(
                cpu,
                &mut transcript,
                claim,
                stage.folding,
                sumcheck_pow_bits,
                self.variant(),
            )?;
            if defer_initial_form {
                folding_challenges.extend_from_slice(&challenges);
                scale *= batching;
            }
            let Some(next) = stages.get(index + 1) else {
                if defer_initial_form {
                    let (disclosed_main, required) = base_case::verify_deferred(
                        cpu,
                        &mut transcript,
                        parameters,
                        stage,
                        folded_claim,
                        &root,
                        &challenges,
                    )?;
                    transcript.finish()?;
                    assert_eq!(
                        folding_challenges.len() + disclosed_main.len().ilog2() as usize,
                        parameters.num_variables
                    );
                    return Ok(Some(DeferredLinearCheck {
                        folding_challenges,
                        scale,
                        disclosed_main,
                        required,
                    }));
                }
                base_case::verify(cpu, &mut transcript, parameters, stage, folded_claim, &root, &challenges)?;
                transcript.finish()?;
                return Ok(None);
            };
            let next_is_last = index + 2 == stages.len();
            let query_pow_bits = parameters.pow_bits;
            let switch = CodeSwitch { cpu, source: stage, next, next_is_last, ood_pow_bits, query_pow_bits };
            (claim, root) = switch.verify(&mut transcript, folded_claim, &root, &challenges)?;
        }
        Err(Error::InvalidProof("missing the final zo0k stage"))
    }
}
