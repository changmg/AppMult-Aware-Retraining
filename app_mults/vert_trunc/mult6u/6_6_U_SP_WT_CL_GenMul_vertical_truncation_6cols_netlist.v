/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Mon Sep  1 21:18:05 2025
/////////////////////////////////////////////////////////////


module mult_6x6_seq ( clk, in, w, out );
  input [5:0] in;
  input [5:0] w;
  output [11:0] out;
  input clk;
  wire   n71, n72, n73, n74, n75, n76, n77, n78, n79, n80, n81, n82, n83, n84,
         n85, n86, \out[0] , n88, n89, n90, n91, n92, n93, n94, n95, n96, n97,
         n98, n99, n100, n101, n102, n103, n104, n105, n106, n107, n108, n109,
         n110, n111, n112, n113, n114, n115, n116, n117, n118, n119, n120,
         n121, n122, n123, n124, n125, n126, n127, n128, n129, n130, n131,
         n132, n133, n134, n135, n136, n137, n138, n139, n140, n141, n142,
         n143, n144, n145, n146, n147, n148, n149, n150, n151, n152, n153,
         n154;
  wire   [5:0] in_reg;
  wire   [5:0] w_reg;
  assign out[5] = \out[0] ;
  assign out[4] = \out[0] ;
  assign out[3] = \out[0] ;
  assign out[2] = \out[0] ;
  assign out[1] = \out[0] ;
  assign out[0] = \out[0] ;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n83), .CLK(clk), .QN(in_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n82), .CLK(clk), .QN(in_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n81), .CLK(clk), .QN(in_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n80), .CLK(clk), .QN(in_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n79), .CLK(clk), .QN(in_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n78), .CLK(clk), .QN(w_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n77), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n76), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n75), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n74), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n73), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n72), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[9]  ( .D(n85), .CLK(clk), .QN(out[9]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n84), .CLK(clk), .QN(out[8]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[7]  ( .D(n71), .CLK(clk), .QN(out[7]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[6]  ( .D(n86), .CLK(clk), .QN(out[6]) );
  TIELOx1_ASAP7_75t_R U88 ( .L(\out[0] ) );
  OAI21xp33_ASAP7_75t_R U89 ( .A1(n107), .A2(n106), .B(n139), .Y(n105) );
  AOI22xp33_ASAP7_75t_R U90 ( .A1(in_reg[3]), .A2(w_reg[5]), .B1(w_reg[3]), 
        .B2(in_reg[5]), .Y(n106) );
  OAI21xp33_ASAP7_75t_R U91 ( .A1(n104), .A2(n103), .B(n102), .Y(n112) );
  AOI22xp33_ASAP7_75t_R U92 ( .A1(in_reg[3]), .A2(w_reg[4]), .B1(w_reg[3]), 
        .B2(in_reg[4]), .Y(n104) );
  OAI21xp33_ASAP7_75t_R U93 ( .A1(n91), .A2(n109), .B(n111), .Y(n90) );
  OAI21xp33_ASAP7_75t_R U94 ( .A1(n94), .A2(n104), .B(n93), .Y(n92) );
  AOI22xp33_ASAP7_75t_R U95 ( .A1(w_reg[4]), .A2(in_reg[5]), .B1(in_reg[4]), 
        .B2(w_reg[5]), .Y(n115) );
  OAI21xp33_ASAP7_75t_R U96 ( .A1(n98), .A2(n96), .B(n97), .Y(n95) );
  AOI22xp33_ASAP7_75t_R U97 ( .A1(in_reg[3]), .A2(w_reg[3]), .B1(w_reg[5]), 
        .B2(in_reg[1]), .Y(n98) );
  OAI21xp33_ASAP7_75t_R U98 ( .A1(n131), .A2(n130), .B(n120), .Y(n147) );
  OAI21xp33_ASAP7_75t_R U99 ( .A1(n131), .A2(n132), .B(n130), .Y(n120) );
  AOI21xp33_ASAP7_75t_R U100 ( .A1(n131), .A2(n130), .B(n146), .Y(n154) );
  OAI21xp33_ASAP7_75t_R U101 ( .A1(n136), .A2(n138), .B(n140), .Y(n135) );
  INVxp33_ASAP7_75t_R U102 ( .A(w[1]), .Y(n74) );
  INVxp33_ASAP7_75t_R U103 ( .A(w[2]), .Y(n75) );
  INVxp33_ASAP7_75t_R U104 ( .A(w[3]), .Y(n76) );
  INVxp33_ASAP7_75t_R U105 ( .A(w[4]), .Y(n77) );
  INVxp33_ASAP7_75t_R U106 ( .A(w[5]), .Y(n78) );
  INVxp33_ASAP7_75t_R U107 ( .A(in[5]), .Y(n83) );
  INVxp33_ASAP7_75t_R U108 ( .A(in[2]), .Y(n80) );
  INVxp33_ASAP7_75t_R U109 ( .A(in[3]), .Y(n81) );
  INVxp33_ASAP7_75t_R U110 ( .A(in[4]), .Y(n82) );
  INVxp33_ASAP7_75t_R U111 ( .A(in[1]), .Y(n79) );
  AND2x2_ASAP7_75t_R U112 ( .A(in_reg[4]), .B(w_reg[1]), .Y(n91) );
  NAND2xp33_ASAP7_75t_R U113 ( .A(in_reg[3]), .B(w_reg[3]), .Y(n89) );
  NAND2xp33_ASAP7_75t_R U114 ( .A(w_reg[5]), .B(in_reg[1]), .Y(n88) );
  NAND2xp33_ASAP7_75t_R U115 ( .A(w_reg[4]), .B(in_reg[2]), .Y(n97) );
  MAJIxp5_ASAP7_75t_R U116 ( .A(n89), .B(n88), .C(n97), .Y(n111) );
  NAND2xp33_ASAP7_75t_R U117 ( .A(in_reg[5]), .B(w_reg[2]), .Y(n109) );
  OAI31xp33_ASAP7_75t_R U118 ( .A1(n91), .A2(n111), .A3(n109), .B(n90), .Y(
        n121) );
  NAND4xp25_ASAP7_75t_R U119 ( .A(in_reg[3]), .B(w_reg[3]), .C(w_reg[4]), .D(
        in_reg[4]), .Y(n102) );
  INVxp33_ASAP7_75t_R U120 ( .A(n102), .Y(n94) );
  NAND2xp33_ASAP7_75t_R U121 ( .A(w_reg[5]), .B(in_reg[2]), .Y(n103) );
  INVxp33_ASAP7_75t_R U122 ( .A(n103), .Y(n93) );
  OAI31xp33_ASAP7_75t_R U123 ( .A1(n94), .A2(n93), .A3(n104), .B(n92), .Y(n122) );
  XOR2xp5_ASAP7_75t_R U124 ( .A(n121), .B(n122), .Y(n101) );
  AND4x1_ASAP7_75t_R U125 ( .A(in_reg[3]), .B(w_reg[3]), .C(w_reg[5]), .D(
        in_reg[1]), .Y(n96) );
  OAI31xp33_ASAP7_75t_R U126 ( .A1(n98), .A2(n97), .A3(n96), .B(n95), .Y(n145)
         );
  AND2x2_ASAP7_75t_R U127 ( .A(in_reg[5]), .B(w_reg[1]), .Y(n100) );
  NAND4xp25_ASAP7_75t_R U128 ( .A(in_reg[4]), .B(in_reg[5]), .C(w_reg[2]), .D(
        w_reg[1]), .Y(n99) );
  A2O1A1Ixp33_ASAP7_75t_R U129 ( .A1(w_reg[2]), .A2(in_reg[4]), .B(n100), .C(
        n99), .Y(n144) );
  NOR2xp33_ASAP7_75t_R U130 ( .A(n145), .B(n144), .Y(n143) );
  NAND2xp33_ASAP7_75t_R U131 ( .A(n101), .B(n143), .Y(n151) );
  OAI21xp33_ASAP7_75t_R U132 ( .A1(n101), .A2(n143), .B(n151), .Y(n71) );
  AND4x1_ASAP7_75t_R U133 ( .A(in_reg[3]), .B(w_reg[3]), .C(w_reg[5]), .D(
        in_reg[5]), .Y(n107) );
  NAND2xp33_ASAP7_75t_R U134 ( .A(w_reg[4]), .B(in_reg[4]), .Y(n139) );
  OAI31xp33_ASAP7_75t_R U135 ( .A1(n107), .A2(n139), .A3(n106), .B(n105), .Y(
        n108) );
  INVxp33_ASAP7_75t_R U136 ( .A(n108), .Y(n113) );
  HAxp5_ASAP7_75t_R U137 ( .A(n112), .B(n113), .SN(n124) );
  INVxp33_ASAP7_75t_R U138 ( .A(n109), .Y(n110) );
  A2O1A1Ixp33_ASAP7_75t_R U139 ( .A1(in_reg[4]), .A2(w_reg[1]), .B(n111), .C(
        n110), .Y(n123) );
  NOR2xp33_ASAP7_75t_R U140 ( .A(n124), .B(n123), .Y(n131) );
  NAND2xp33_ASAP7_75t_R U141 ( .A(n113), .B(n112), .Y(n119) );
  NAND2xp33_ASAP7_75t_R U142 ( .A(w_reg[5]), .B(in_reg[5]), .Y(n138) );
  NOR2xp33_ASAP7_75t_R U143 ( .A(n139), .B(n138), .Y(n114) );
  NOR2xp33_ASAP7_75t_R U144 ( .A(n115), .B(n114), .Y(n134) );
  NAND2xp33_ASAP7_75t_R U145 ( .A(w_reg[3]), .B(in_reg[5]), .Y(n117) );
  NAND2xp33_ASAP7_75t_R U146 ( .A(in_reg[3]), .B(w_reg[5]), .Y(n116) );
  MAJIxp5_ASAP7_75t_R U147 ( .A(n139), .B(n117), .C(n116), .Y(n133) );
  HAxp5_ASAP7_75t_R U148 ( .A(n134), .B(n133), .SN(n118) );
  NAND2xp33_ASAP7_75t_R U149 ( .A(n119), .B(n118), .Y(n130) );
  NOR2xp33_ASAP7_75t_R U150 ( .A(n119), .B(n118), .Y(n132) );
  NAND2xp33_ASAP7_75t_R U151 ( .A(n122), .B(n121), .Y(n125) );
  HAxp5_ASAP7_75t_R U152 ( .A(n124), .B(n123), .SN(n126) );
  NOR2xp33_ASAP7_75t_R U153 ( .A(n125), .B(n126), .Y(n129) );
  INVxp33_ASAP7_75t_R U154 ( .A(n125), .Y(n128) );
  INVxp33_ASAP7_75t_R U155 ( .A(n126), .Y(n127) );
  HAxp5_ASAP7_75t_R U156 ( .A(n128), .B(n127), .SN(n150) );
  NOR2xp33_ASAP7_75t_R U157 ( .A(n151), .B(n150), .Y(n149) );
  NOR2xp33_ASAP7_75t_R U158 ( .A(n129), .B(n149), .Y(n148) );
  NOR2xp33_ASAP7_75t_R U159 ( .A(n147), .B(n148), .Y(n146) );
  INVxp33_ASAP7_75t_R U160 ( .A(n132), .Y(n141) );
  INVxp33_ASAP7_75t_R U161 ( .A(n139), .Y(n136) );
  NAND2xp33_ASAP7_75t_R U162 ( .A(n134), .B(n133), .Y(n140) );
  OAI21xp33_ASAP7_75t_R U163 ( .A1(n136), .A2(n140), .B(n135), .Y(n137) );
  HAxp5_ASAP7_75t_R U164 ( .A(n141), .B(n137), .SN(n153) );
  NOR2xp33_ASAP7_75t_R U165 ( .A(n154), .B(n153), .Y(n152) );
  AOI31xp33_ASAP7_75t_R U166 ( .A1(n141), .A2(n140), .A3(n139), .B(n138), .Y(
        n142) );
  NOR2xp33_ASAP7_75t_R U167 ( .A(n152), .B(n142), .Y(n73) );
  AO21x1_ASAP7_75t_R U168 ( .A1(n145), .A2(n144), .B(n143), .Y(n86) );
  AO21x1_ASAP7_75t_R U169 ( .A1(n148), .A2(n147), .B(n146), .Y(n85) );
  AO21x1_ASAP7_75t_R U170 ( .A1(n151), .A2(n150), .B(n149), .Y(n84) );
  AO21x1_ASAP7_75t_R U171 ( .A1(n154), .A2(n153), .B(n152), .Y(n72) );
endmodule

