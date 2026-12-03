//===-- RISCVVectorMaskCopy.cpp - Use vmmv.m for mask register copies -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Vector register COPYs are lowered to whole register moves (vmv1r.v) unless
/// copyPhysReg can prove a vmv.v.v is equivalent. Masks are always in a single
/// VR, but the instruction that produces them often runs at a different LMUL,
/// so mask copies are usually lowered to vmv1r.v.
///
/// This pass runs after ExpandPostRAPseudos and replaces a vmv1r.v whose
/// source was produced by a mask-producing instruction (destination EEW=1)
/// with vmand.mm vd, vs, vs (vmmv.m). The mask producer only defines the first
/// VL bits of its destination, and mask destinations are always tail agnostic,
/// so copying VL bits is sufficient as long as VL has not changed between the
/// producer and the copy. vmand.mm only depends on VL, so SEW/LMUL changes by
/// VL-preserving vsetvlis are fine.
///
//===----------------------------------------------------------------------===//

#include "RISCV.h"
#include "RISCVInstrInfo.h"
#include "RISCVSubtarget.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/MachineFunctionAnalysisManager.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/IR/Analysis.h"

using namespace llvm;

#define DEBUG_TYPE "riscv-vector-mask-copy"
#define RISCV_VECTOR_MASK_COPY_NAME "RISC-V Vector Mask Copy"

STATISTIC(NumMaskCopies, "Number of vmv1r.v mask copies replaced by vmmv.m");

namespace {

struct RISCVVectorMaskCopyLegacy : public MachineFunctionPass {
  static char ID;

  RISCVVectorMaskCopyLegacy() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return RISCV_VECTOR_MASK_COPY_NAME; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override;
};

} // namespace

char RISCVVectorMaskCopyLegacy::ID = 0;
INITIALIZE_PASS(RISCVVectorMaskCopyLegacy, DEBUG_TYPE,
                RISCV_VECTOR_MASK_COPY_NAME, false, false)

/// Returns true if \p MI is a vector pseudo whose explicit destination is a
/// mask (EEW=1) in a single vector register.
static bool isMaskProducer(const MachineInstr &MI, const RISCVInstrInfo &TII) {
  const MCInstrDesc &Desc = MI.getDesc();
  uint64_t TSFlags = Desc.TSFlags;
  if (!RISCVII::hasSEWOp(TSFlags) || !RISCVII::hasVLOp(TSFlags))
    return false;
  // vcpop.m/vfirst.m also use sew_mask but write a GPR. Check the destination
  // before asking for its EEW.
  if (MI.getNumExplicitDefs() != 1 || !MI.getOperand(0).isReg() ||
      !RISCV::VRRegClass.contains(MI.getOperand(0).getReg()))
    return false;
  // getRVVMCOpcode returns 0 for opcodes not in the pseudo table. Opcode 0's
  // TSFlags would decode as DestEEW = EEW1, so don't use it.
  unsigned MCOpc = RISCV::getRVVMCOpcode(MI.getOpcode());
  if (!MCOpc)
    return false;
  unsigned Log2SEW = MI.getOperand(RISCVII::getSEWOpNum(Desc)).getImm();
  return RISCV::getDestLog2EEW(TII.get(MCOpc), Log2SEW) == 0;
}

/// Return the PseudoVMAND_MM_B* opcode matching the SEW/LMUL ratio of the
/// mask producer \p Def.
static unsigned getVMANDOpcode(const MachineInstr &Def) {
  const MCInstrDesc &Desc = Def.getDesc();
  unsigned Log2SEW = Def.getOperand(RISCVII::getSEWOpNum(Desc)).getImm();
  // Mask instructions use Log2SEW = 0 to mean SEW=8.
  unsigned SEW = Log2SEW ? 1U << Log2SEW : 8;
  RISCVVType::VLMUL LMul = RISCVII::getLMul(Desc.TSFlags);
  switch (RISCVVType::getSEWLMULRatio(SEW, LMul)) {
  default:
    return 0;
  case 1:
    return RISCV::PseudoVMAND_MM_B1;
  case 2:
    return RISCV::PseudoVMAND_MM_B2;
  case 4:
    return RISCV::PseudoVMAND_MM_B4;
  case 8:
    return RISCV::PseudoVMAND_MM_B8;
  case 16:
    return RISCV::PseudoVMAND_MM_B16;
  case 32:
    return RISCV::PseudoVMAND_MM_B32;
  case 64:
    return RISCV::PseudoVMAND_MM_B64;
  }
}

/// Replace the whole register move \p MI with a vmand.mm that copies the mask
/// produced by \p Def. Returns the new instruction, or nullptr on failure.
static MachineInstr *convertToVMAND(MachineInstr &MI, const MachineInstr &Def,
                                    const RISCVInstrInfo &TII) {
  unsigned Opc = getVMANDOpcode(Def);
  if (!Opc)
    return nullptr;

  const MachineOperand &Dst = MI.getOperand(0);
  const MachineOperand &Src = MI.getOperand(1);
  MachineBasicBlock &MBB = *MI.getParent();
  auto MIB = BuildMI(MBB, MI, MI.getDebugLoc(), TII.get(Opc), Dst.getReg())
                 .addReg(Src.getReg())
                 .addReg(Src.getReg(), getKillRegState(Src.isKill()))
                 .add(Def.getOperand(RISCVII::getVLOpNum(Def.getDesc())))
                 .addImm(0) // SEW
                 .addReg(RISCV::VL, RegState::Implicit)
                 .addReg(RISCV::VTYPE, RegState::Implicit);
  // Keep any extra implicit operands, such as the implicit use of the original
  // (possibly larger) copy source that copyPhysReg adds.
  for (const MachineOperand &MO : llvm::drop_begin(MI.operands(), 2)) {
    if (MO.isReg() && MO.isImplicit() && MO.getReg() != RISCV::VTYPE)
      MIB.add(MO);
  }
  MI.eraseFromParent();
  ++NumMaskCopies;
  return MIB;
}

static bool runOnMBB(MachineBasicBlock &MBB, const RISCVInstrInfo &TII,
                     const TargetRegisterInfo &TRI) {
  // Vector registers holding a mask that was produced while the current VL
  // was in effect, mapped to the instruction that produced it.
  SmallVector<std::pair<MCRegister, const MachineInstr *>, 8> MaskDefs;
  auto Lookup = [&](MCRegister Reg) -> const MachineInstr * {
    for (const auto &[R, Def] : MaskDefs)
      if (R == Reg)
        return Def;
    return nullptr;
  };
  auto Clobber = [&](MCRegister Reg) {
    llvm::erase_if(
        MaskDefs, [&](const auto &P) { return TRI.regsOverlap(P.first, Reg); });
  };

  bool Changed = false;
  for (MachineInstr &MI : llvm::make_early_inc_range(MBB)) {
    if (MI.isDebugInstr())
      continue;

    MachineInstr *CurMI = &MI;
    if (MI.getOpcode() == RISCV::VMV1R_V) {
      if (const MachineInstr *Def = Lookup(MI.getOperand(1).getReg())) {
        if (MachineInstr *NewMI = convertToVMAND(MI, *Def, TII)) {
          CurMI = NewMI;
          Changed = true;
        }
      }
    }

    // Anything that may change VL invalidates all tracked masks. A
    // vsetvli x0, x0 implicitly defines VL but preserves its value.
    if (RISCVInstrInfo::isVectorConfigInstr(*CurMI)) {
      if (!RISCVInstrInfo::isVLPreservingConfig(*CurMI))
        MaskDefs.clear();
    } else if (CurMI->isCall() || CurMI->isInlineAsm() ||
               CurMI->modifiesRegister(RISCV::VL, /*TRI=*/nullptr)) {
      MaskDefs.clear();
    }

    for (const MachineOperand &MO : CurMI->operands()) {
      if (MO.isRegMask()) {
        llvm::erase_if(MaskDefs, [&](const auto &P) {
          return MO.clobbersPhysReg(P.first);
        });
      } else if (MO.isReg() && MO.isDef() && MO.getReg().isPhysical()) {
        Clobber(MO.getReg());
      }
    }

    if (isMaskProducer(*CurMI, TII))
      MaskDefs.push_back({CurMI->getOperand(0).getReg(), CurMI});
  }
  return Changed;
}

static bool runVectorMaskCopy(MachineFunction &MF) {
  const auto &ST = MF.getSubtarget<RISCVSubtarget>();
  if (!ST.hasVInstructions() || ST.getCLOpts().prefer_whole_register_move)
    return false;

  const RISCVInstrInfo &TII = *ST.getInstrInfo();
  const TargetRegisterInfo &TRI = *ST.getRegisterInfo();
  bool Changed = false;
  for (MachineBasicBlock &MBB : MF)
    Changed |= runOnMBB(MBB, TII, TRI);
  return Changed;
}

FunctionPass *llvm::createRISCVVectorMaskCopyLegacyPass() {
  return new RISCVVectorMaskCopyLegacy();
}

bool RISCVVectorMaskCopyLegacy::runOnMachineFunction(MachineFunction &MF) {
  if (skipFunction(MF.getFunction()))
    return false;
  return runVectorMaskCopy(MF);
}

PreservedAnalyses
RISCVVectorMaskCopyPass::run(MachineFunction &MF,
                             MachineFunctionAnalysisManager &MFAM) {
  if (!runVectorMaskCopy(MF))
    return PreservedAnalyses::all();
  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}
