/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Sun Aug 24 17:45:39 2025
/////////////////////////////////////////////////////////////


module mult_4x4_seq ( clk, in, w, out );
  input [3:0] in;
  input [3:0] w;
  output [7:0] out;
  input clk;
  wire   n60, n61, n62, n63, n64, n65, n66, n67, n68, n69, n70, n71, n72, n73,
         n74, n75, n76, n77, n78, n79, n80, n81, n82, n83, n84, n85, n86, n87,
         n88, n89, n90, n91, n92, n93, n94, n95, n96, n97, n98, n99, n100,
         n101, n102, n103, n104, n105, n106, n107, n108, n109, n110, n111,
         n112, n113, n114, n115, n116, n117, n118, n119, n120, n121, n122,
         n123, n124, n125, n126, n127, n128, n129, n130, n131;
  wire   [3:0] in_reg;
  wire   [3:0] w_reg;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n70), .CLK(clk), .QN(in_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n69), .CLK(clk), .QN(in_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n68), .CLK(clk), .QN(in_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[0]  ( .D(n67), .CLK(clk), .QN(in_reg[0]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n66), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n65), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n64), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[0]  ( .D(n63), .CLK(clk), .QN(w_reg[0]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[7]  ( .D(n74), .CLK(clk), .QN(out[7]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[6]  ( .D(n71), .CLK(clk), .QN(out[6]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[5]  ( .D(n73), .CLK(clk), .QN(out[5]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[4]  ( .D(n62), .CLK(clk), .QN(out[4]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[3]  ( .D(n72), .CLK(clk), .QN(out[3]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[2]  ( .D(n61), .CLK(clk), .QN(out[2]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[1]  ( .D(n60), .CLK(clk), .QN(out[1]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[0]  ( .D(n75), .CLK(clk), .QN(out[0]) );
  AOI22xp33_ASAP7_75t_R U78 ( .A1(w_reg[2]), .A2(in_reg[1]), .B1(w_reg[3]), 
        .B2(in_reg[0]), .Y(n102) );
  OAI21xp33_ASAP7_75t_R U79 ( .A1(n99), .A2(n97), .B(n98), .Y(n96) );
  OAI21xp33_ASAP7_75t_R U80 ( .A1(n102), .A2(n101), .B(n100), .Y(n110) );
  AOI22xp33_ASAP7_75t_R U81 ( .A1(w_reg[2]), .A2(in_reg[2]), .B1(in_reg[3]), 
        .B2(w_reg[1]), .Y(n97) );
  OAI21xp33_ASAP7_75t_R U82 ( .A1(n84), .A2(n102), .B(n83), .Y(n82) );
  OAI21xp33_ASAP7_75t_R U83 ( .A1(n97), .A2(n95), .B(n94), .Y(n104) );
  INVxp33_ASAP7_75t_R U84 ( .A(in[1]), .Y(n68) );
  INVxp33_ASAP7_75t_R U85 ( .A(in[0]), .Y(n67) );
  INVxp33_ASAP7_75t_R U86 ( .A(in[3]), .Y(n70) );
  INVxp33_ASAP7_75t_R U87 ( .A(in[2]), .Y(n69) );
  INVxp33_ASAP7_75t_R U88 ( .A(w[0]), .Y(n63) );
  INVxp33_ASAP7_75t_R U89 ( .A(w[1]), .Y(n64) );
  INVxp33_ASAP7_75t_R U90 ( .A(w[3]), .Y(n66) );
  INVxp33_ASAP7_75t_R U91 ( .A(w[2]), .Y(n65) );
  NAND2xp33_ASAP7_75t_R U92 ( .A(in_reg[0]), .B(w_reg[0]), .Y(n75) );
  NAND2xp33_ASAP7_75t_R U93 ( .A(w_reg[1]), .B(in_reg[1]), .Y(n85) );
  NAND4xp25_ASAP7_75t_R U94 ( .A(w_reg[2]), .B(in_reg[2]), .C(in_reg[0]), .D(
        w_reg[0]), .Y(n77) );
  NAND2xp33_ASAP7_75t_R U95 ( .A(w_reg[2]), .B(in_reg[0]), .Y(n87) );
  NAND2xp33_ASAP7_75t_R U96 ( .A(in_reg[2]), .B(w_reg[0]), .Y(n86) );
  NAND2xp33_ASAP7_75t_R U97 ( .A(n87), .B(n86), .Y(n76) );
  NAND2xp33_ASAP7_75t_R U98 ( .A(n77), .B(n76), .Y(n79) );
  NOR2xp33_ASAP7_75t_R U99 ( .A(n85), .B(n79), .Y(n78) );
  NAND4xp25_ASAP7_75t_R U100 ( .A(w_reg[1]), .B(in_reg[1]), .C(in_reg[0]), .D(
        w_reg[0]), .Y(n130) );
  NOR2xp33_ASAP7_75t_R U101 ( .A(n78), .B(n130), .Y(n89) );
  INVxp33_ASAP7_75t_R U102 ( .A(n89), .Y(n81) );
  A2O1A1Ixp33_ASAP7_75t_R U103 ( .A1(n85), .A2(n79), .B(n78), .C(n130), .Y(n80) );
  NAND2xp33_ASAP7_75t_R U104 ( .A(n81), .B(n80), .Y(n61) );
  NAND4xp25_ASAP7_75t_R U105 ( .A(w_reg[2]), .B(w_reg[3]), .C(in_reg[1]), .D(
        in_reg[0]), .Y(n100) );
  INVxp33_ASAP7_75t_R U106 ( .A(n100), .Y(n84) );
  NAND2xp33_ASAP7_75t_R U107 ( .A(in_reg[2]), .B(w_reg[1]), .Y(n101) );
  INVxp33_ASAP7_75t_R U108 ( .A(n101), .Y(n83) );
  OAI31xp33_ASAP7_75t_R U109 ( .A1(n84), .A2(n83), .A3(n102), .B(n82), .Y(n107) );
  NAND2xp33_ASAP7_75t_R U110 ( .A(in_reg[3]), .B(w_reg[0]), .Y(n105) );
  MAJIxp5_ASAP7_75t_R U111 ( .A(n87), .B(n86), .C(n85), .Y(n106) );
  FAx1_ASAP7_75t_R U112 ( .A(n107), .B(n105), .CI(n106), .SN(n88) );
  NAND2xp33_ASAP7_75t_R U113 ( .A(n89), .B(n88), .Y(n129) );
  OAI21xp33_ASAP7_75t_R U114 ( .A1(n89), .A2(n88), .B(n129), .Y(n72) );
  NAND4xp25_ASAP7_75t_R U115 ( .A(w_reg[2]), .B(in_reg[2]), .C(in_reg[3]), .D(
        w_reg[3]), .Y(n91) );
  INVxp33_ASAP7_75t_R U116 ( .A(n91), .Y(n120) );
  NAND2xp33_ASAP7_75t_R U117 ( .A(w_reg[2]), .B(in_reg[2]), .Y(n90) );
  NAND3xp33_ASAP7_75t_R U118 ( .A(in_reg[3]), .B(w_reg[3]), .C(n90), .Y(n118)
         );
  AND2x2_ASAP7_75t_R U119 ( .A(w_reg[2]), .B(in_reg[3]), .Y(n92) );
  A2O1A1Ixp33_ASAP7_75t_R U120 ( .A1(w_reg[3]), .A2(in_reg[2]), .B(n92), .C(
        n91), .Y(n103) );
  INVxp33_ASAP7_75t_R U121 ( .A(n103), .Y(n93) );
  NAND2xp33_ASAP7_75t_R U122 ( .A(w_reg[3]), .B(in_reg[1]), .Y(n95) );
  NAND4xp25_ASAP7_75t_R U123 ( .A(w_reg[2]), .B(in_reg[2]), .C(in_reg[3]), .D(
        w_reg[1]), .Y(n94) );
  NAND2xp33_ASAP7_75t_R U124 ( .A(n93), .B(n104), .Y(n117) );
  NOR2xp33_ASAP7_75t_R U125 ( .A(n118), .B(n117), .Y(n119) );
  INVxp33_ASAP7_75t_R U126 ( .A(n94), .Y(n99) );
  INVxp33_ASAP7_75t_R U127 ( .A(n95), .Y(n98) );
  OAI31xp33_ASAP7_75t_R U128 ( .A1(n99), .A2(n98), .A3(n97), .B(n96), .Y(n109)
         );
  NAND2xp33_ASAP7_75t_R U129 ( .A(n109), .B(n110), .Y(n115) );
  XOR2xp5_ASAP7_75t_R U130 ( .A(n104), .B(n103), .Y(n114) );
  NOR2xp33_ASAP7_75t_R U131 ( .A(n115), .B(n114), .Y(n116) );
  INVxp33_ASAP7_75t_R U132 ( .A(n105), .Y(n108) );
  MAJx2_ASAP7_75t_R U133 ( .A(n108), .B(n107), .C(n106), .Y(n111) );
  XOR2xp5_ASAP7_75t_R U134 ( .A(n110), .B(n109), .Y(n112) );
  AND2x2_ASAP7_75t_R U135 ( .A(n111), .B(n112), .Y(n113) );
  HAxp5_ASAP7_75t_R U136 ( .A(n112), .B(n111), .SN(n128) );
  NOR2xp33_ASAP7_75t_R U137 ( .A(n129), .B(n128), .Y(n127) );
  NOR2xp33_ASAP7_75t_R U138 ( .A(n113), .B(n127), .Y(n123) );
  HAxp5_ASAP7_75t_R U139 ( .A(n115), .B(n114), .SN(n122) );
  NOR2xp33_ASAP7_75t_R U140 ( .A(n123), .B(n122), .Y(n121) );
  NOR2xp33_ASAP7_75t_R U141 ( .A(n116), .B(n121), .Y(n126) );
  HAxp5_ASAP7_75t_R U142 ( .A(n118), .B(n117), .SN(n125) );
  NOR2xp33_ASAP7_75t_R U143 ( .A(n126), .B(n125), .Y(n124) );
  NOR3xp33_ASAP7_75t_R U144 ( .A(n120), .B(n119), .C(n124), .Y(n74) );
  AO21x1_ASAP7_75t_R U145 ( .A1(n123), .A2(n122), .B(n121), .Y(n73) );
  AO21x1_ASAP7_75t_R U146 ( .A1(n126), .A2(n125), .B(n124), .Y(n71) );
  AO21x1_ASAP7_75t_R U147 ( .A1(n129), .A2(n128), .B(n127), .Y(n62) );
  AND2x2_ASAP7_75t_R U148 ( .A(in_reg[1]), .B(w_reg[0]), .Y(n131) );
  A2O1A1Ixp33_ASAP7_75t_R U149 ( .A1(in_reg[0]), .A2(w_reg[1]), .B(n131), .C(
        n130), .Y(n60) );
endmodule

